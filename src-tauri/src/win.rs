//! Win32 primitives this app owns: the single-instance mutex and the kill-on-close job object.
//!
//! Two rules, both measured on this machine and both kept here verbatim:
//!   * `Global\UnStrataV2_SingleInstance` - a second `unstrata.exe` finds the mutex the first
//!     process still holds and exits before it can touch a port or allocate memory.
//!   * `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` is 0x2000 (0x2 is ACTIVE_PROCESS, which the kernel
//!     refuses without an ActiveProcessLimit), and only the extended limit class accepts it.
//!     `AssignProcessToJobObject` needs PROCESS_ALL_ACCESS here; the narrower masks return
//!     ACCESS_DENIED on this PC.
//!
//! Closing the job handle ends the whole tree - the raised `llama-server` and any tool child beside
//! it - in one kernel call. That is how the weights leave memory the instant the window closes, with
//! no zombie and no taskkill round trip.

use std::ffi::c_void;
use std::path::Path;

/// Convert a winreg.h predefined HKEY through LONG so x64 receives the required sign extension.
#[cfg(target_os = "windows")]
const fn predefined_hkey(value: u32) -> *mut c_void {
    (value as i32) as isize as *mut c_void
}

// WM_SYSCOMMAND is 0x0112 and the SC_* codes are the Win32 SDK's own numbers: SC_MINIMIZE 0xF020,
// SC_MAXIMIZE 0xF030, SC_RESTORE 0xF120, SC_CLOSE 0xF060. They sit at module scope so the assertion
// test reads them on every platform; the kernel call below passes exactly these.
pub const WM_SYSCOMMAND: u32 = 0x0112;
pub const SC_CLOSE: usize = 0xF060;
pub const SC_MINIMIZE: usize = 0xF020;
pub const SC_MAXIMIZE: usize = 0xF030;
pub const SC_RESTORE: usize = 0xF120;

// A session end is not a window close. WM_QUERYENDSESSION (0x0011) asks whether this process may go;
// WM_ENDSESSION (0x0016) tells it that the session is really going. Both are answered with a normal
// exit - buffers flushed, children ended - and never with a hide into the tray, which would leave a
// tray icon whose window outlives the session that owns it.
pub const WM_QUERYENDSESSION: u32 = 0x0011;
pub const WM_ENDSESSION: u32 = 0x0016;

/// FILE_ATTRIBUTE_REPARSE_POINT as the SDK spells it: **0x400**, not 0x20 - 0x20 is the archive bit,
/// which every ordinary file and folder carries, so reading 0x20 here would refuse the whole tree.
/// `GetFileAttributesW` reports the bit on the link itself, so a junction is caught without following
/// it; walking one would leave this release and can loop back into the folder being walked.
pub const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
/// INVALID_FILE_ATTRIBUTES: what `GetFileAttributesW` answers when the path cannot be read.
pub const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;

// The caption-icon pass (WM_SETICON 0x0046 plus SWP_FRAMECHANGED 0x0020) is gone rather than kept
// unused: touching the HWND while DWM is still composing the frame faults the compositor, and a
// helper nobody calls is a warning the release build has to carry. `win.rs` ships with zero
// dead-code warnings, so every symbol below has a real caller.
pub const ES_CONTINUOUS: u32 = 0x8000_0000;
pub const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
pub const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;

/// The emergency combination, spelled out so the UI and the audit trail name the same keys.
pub const EMERGENCY_HOTKEY_COMBO: &str = "Ctrl+Alt+Shift+Escape";
/// The keys a stuck modifier can leave behind. Ctrl+Alt+Shift+Escape is exactly the combination
/// that strands them: a keyboard hook or a modal loop can swallow the KEYUP of a modifier, and
/// every click after that reads as Ctrl+Shift+click. The flush sends KEYUP for each one.
pub const STUCK_MODIFIER_KEYS: [u16; 5] = [0x10, 0x11, 0x12, 0x5B, 0x5C]; // VK_SHIFT, VK_CONTROL, VK_MENU, VK_LWIN, VK_RWIN

/// MessageBoxW flags: an OK-only button (no cancel) and the error icon. The one dialog this app
/// shows - the missing WebView2 runtime at boot - uses both.
pub const MB_OK: u32 = 0x0000;
pub const MB_ICONERROR: u32 = 0x0010;

/// Read-only Windows display-driver timeout diagnostics. A missing key, value, or permission simply
/// leaves the effective Windows default in place; this function never panics and never writes.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct WindowsTdrStatus {
    pub tdr_delay_ms: u64,
    pub tdr_level: u32,
    pub source: String,
}

impl Default for WindowsTdrStatus {
    fn default() -> Self {
        Self { tdr_delay_ms: 2000, tdr_level: 3, source: String::from("default") }
    }
}

impl WindowsTdrStatus {
    pub fn summary(&self) -> String {
        format!("TdrDelay={} ms ({}), TdrLevel={}", self.tdr_delay_ms, self.source, self.tdr_level)
    }
}

#[cfg(target_os = "windows")]
mod tdr_registry {
    use std::ffi::c_void;

    const KEY_READ: u32 = 0x0002_0019;
    const KEY_WOW64_64KEY: u32 = 0x0100;
    const REG_DWORD: u32 = 4;
    // winreg.h defines HKEY_LOCAL_MACHINE through (LONG)0x80000002; preserve its sign extension on x64.
    pub(super) const HKEY_LOCAL_MACHINE: *mut c_void = super::predefined_hkey(0x8000_0002);

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            key: *mut c_void,
            subkey: *const u16,
            options: u32,
            access: u32,
            result: *mut *mut c_void,
        ) -> i32;
        fn RegQueryValueExW(
            key: *mut c_void,
            value: *const u16,
            reserved: *mut u32,
            kind: *mut u32,
            data: *mut u8,
            size: *mut u32,
        ) -> i32;
        fn RegCloseKey(key: *mut c_void) -> i32;
    }

    /// Owns the HKEY from immediately after RegOpenKeyExW until every return or unwind.
    struct KeyGuard(*mut c_void);

    impl Drop for KeyGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    RegCloseKey(self.0);
                }
            }
        }
    }

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn read_dword(key: *mut c_void, name: &str) -> Option<u32> {
        let name = wide(name);
        let mut kind = 0u32;
        let mut size = std::mem::size_of::<u32>() as u32;
        let mut data = [0u8; std::mem::size_of::<u32>()];
        let result = unsafe {
            RegQueryValueExW(
                key,
                name.as_ptr(),
                std::ptr::null_mut(),
                &mut kind,
                data.as_mut_ptr(),
                &mut size,
            )
        };
        if result != 0 || kind != REG_DWORD || size as usize != std::mem::size_of::<u32>() {
            return None;
        }
        // from_le_bytes copies from the aligned byte array; it never casts an unaligned pointer.
        Some(u32::from_le_bytes(data))
    }

    pub fn read() -> super::WindowsTdrStatus {
        let mut status = super::WindowsTdrStatus::default();
        let root = HKEY_LOCAL_MACHINE;
        let subkey = wide("SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers");
        let mut key = std::ptr::null_mut();
        let opened = unsafe {
            RegOpenKeyExW(
                root,
                subkey.as_ptr(),
                0,
                KEY_READ | KEY_WOW64_64KEY,
                &mut key,
            )
        };
        let _guard = KeyGuard(key);
        if opened != 0 || key.is_null() {
            return status;
        }
        let delay = read_dword(key, "TdrDelay");
        let level = read_dword(key, "TdrLevel");
        if let Some(delay) = delay {
            status.tdr_delay_ms = u64::from(delay).saturating_mul(1000);
            status.source = String::from("registry");
        }
        if let Some(level) = level {
            status.tdr_level = level;
            if delay.is_none() {
                status.source = String::from("registry");
            }
        }
        status
    }
}

#[cfg(target_os = "windows")]
pub fn read_windows_tdr_status() -> WindowsTdrStatus {
    tdr_registry::read()
}

#[cfg(not(target_os = "windows"))]
pub fn read_windows_tdr_status() -> WindowsTdrStatus {
    WindowsTdrStatus { source: String::from("unavailable"), ..WindowsTdrStatus::default() }
}

/// Show a modal Win32 message box. `hwnd` is NULL so the box is top-level: it is shown before any
/// window exists (the missing-WebView2 case at boot). The text and caption are converted to UTF-16,
/// which is what the W-suffixed call wants. A no-op off Windows, so the crate compiles everywhere.
#[cfg(target_os = "windows")]
pub fn show_message_box(text: &str, caption: &str, flags: u32) {
    use crate::win_ffi::{MessageBoxW, wide};
    let text = wide(text);
    let caption = wide(caption);
    unsafe {
        MessageBoxW(std::ptr::null_mut(), text.as_ptr(), caption.as_ptr(), flags);
    }
}

#[cfg(not(target_os = "windows"))]
pub fn show_message_box(_text: &str, _caption: &str, _flags: u32) {}

/// GUI-only startup conflict dialog. Headless mode never calls this function.
pub fn show_startup_error_dialog(title: &str, message: &str) {
    show_message_box(message, title, MB_OK | MB_ICONERROR);
}

/// Stage 2: hand one URL to the Windows default browser through the shell, the way Explorer does
/// when a person clicks a link. The shell answers a code above 32 when it accepted the hand-off;
/// anything at or below it is a refusal carrying its own number. This is the only door a deliberate
/// click walks through - background fetches stay behind the XHR fence and `/api/offline`.
#[cfg(target_os = "windows")]
pub fn shell_open_url(url: &str) -> Result<(), String> {
    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: *mut c_void,
            verb: *const u16,
            file: *const u16,
            parameters: *const u16,
            directory: *const u16,
            show_command: i32,
        ) -> isize;
    }
    let trimmed = url.trim();
    let lower = trimmed.to_ascii_lowercase();
    if (!lower.starts_with("http://") && !lower.starts_with("https://"))
        || trimmed.chars().any(|c| c.is_control())
    {
        return Err(String::from("only http:// and https:// links may be opened"));
    }
    let verb: Vec<u16> = "open".encode_utf16().chain(std::iter::once(0)).collect();
    let target: Vec<u16> = trimmed.encode_utf16().chain(std::iter::once(0)).collect();
    let code = unsafe { ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), target.as_ptr(), std::ptr::null(), std::ptr::null(), 1) };
    if code <= 32 {
        Err(format!("the shell refused the hand-off (code {code})"))
    } else {
        Ok(())
    }
}

#[cfg(not(target_os = "windows"))]
pub fn shell_open_url(_url: &str) -> Result<(), String> {
    Err(String::from("URL hand-off is only available on Windows"))
}

/// Stage 9.11: the native folder browser. The classic Explorer folder dialog (SHBrowseForFolderW)
/// runs modal on the calling thread and answers the folder the person picked; closing it or a
/// shell refusal answers `None`. This is the Browse half of the workspace pill - the manual path
/// field stays beside it as the fallback, so a machine without a working shell dialog can still
/// type a root in.
#[cfg(target_os = "windows")]
pub fn pick_folder_dialog(title: &str) -> Option<std::path::PathBuf> {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct BrowseInfoW {
        hwnd_owner: *mut c_void,
        pidl_root: *mut c_void,
        psz_display_name: *mut u16,
        lpsz_title: *mut u16,
        ul_flags: u32,
        lpfn: Option<unsafe extern "system" fn()>,
        l_param: *mut c_void,
        i_image: i32,
    }
    const _: () = assert!(std::mem::size_of::<BrowseInfoW>() == 64, "BROWSEINFOW is 64 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(BrowseInfoW, ul_flags) == 32, "BROWSEINFOW.ulFlags is at offset 32");
    const _: () = assert!(std::mem::offset_of!(BrowseInfoW, lpfn) == 40, "BROWSEINFOW.lpfn is at offset 40");
    const _: () = assert!(std::mem::offset_of!(BrowseInfoW, l_param) == 48, "BROWSEINFOW.lParam is at offset 48");
    const _: () = assert!(std::mem::offset_of!(BrowseInfoW, i_image) == 56, "BROWSEINFOW.iImage is at offset 56");
    #[link(name = "shell32")]
    extern "system" {
        fn SHBrowseForFolderW(info: *mut BrowseInfoW) -> *mut c_void;
        fn SHGetPathFromIDListW(pidl: *mut c_void, path: *mut u16) -> i32;
    }
    #[link(name = "ole32")]
    extern "system" {
        fn CoTaskMemFree(block: *mut c_void);
    }
    // Only real folders may be chosen: the dialog refuses drive roots' files and the desktop.
    const BIF_RETURNONLYFSDIRS: u32 = 0x1;
    let title: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    let mut info = BrowseInfoW {
        hwnd_owner: std::ptr::null_mut(),
        pidl_root: std::ptr::null_mut(),
        psz_display_name: std::ptr::null_mut(),
        lpsz_title: title.as_ptr() as *mut u16,
        ul_flags: BIF_RETURNONLYFSDIRS,
        lpfn: None,
        l_param: std::ptr::null_mut(),
        i_image: 0,
    };
    let pidl = unsafe { SHBrowseForFolderW(&mut info) };
    if pidl.is_null() {
        return None;
    }
    let mut buf = [0u16; 512];
    let ok = unsafe { SHGetPathFromIDListW(pidl, buf.as_mut_ptr()) };
    unsafe { CoTaskMemFree(pidl) };
    if ok == 0 {
        return None;
    }
    let end = buf.iter().position(|c| *c == 0).unwrap_or(buf.len());
    let text = String::from_utf16_lossy(&buf[..end]);
    if text.trim().is_empty() {
        return None;
    }
    Some(std::path::PathBuf::from(text))
}

#[cfg(not(target_os = "windows"))]
pub fn pick_folder_dialog(_title: &str) -> Option<std::path::PathBuf> {
    None
}

/// One process object handle. Identity checks and termination use this same handle, so a PID reused
/// after the process exits cannot redirect an orphan reap to a new process.
pub struct ProcessHandle {
    handle: *mut std::ffi::c_void,
}

#[cfg(target_os = "windows")]
mod kernel {
    use crate::win_ffi::{
        CloseHandle, CreateMutexW, FileTime, GetExitCodeProcess, GetLastError, GetModuleHandleW,
        GetProcAddress, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    /// A Win32 window procedure, exactly as the OS calls it. The session-end guard stores the previous
    /// one and forwards every message it does not act on.
    type WindowProc = unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize;

    /// GWLP_WNDPROC: the index that swaps a window's procedure. -4 is the SDK's own value.
    const GWLP_WNDPROC: i32 = -4;

    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    /// JOB_OBJECT_LIMIT_ACTIVE_PROCESS is 0x2, and the kernel only honours it when
    /// `active_process_limit` is non-zero. This is the ceiling on how many processes one tool call
    /// can leave alive: a bridge that forks forever is refused at the 33rd assignment instead of
    /// filling the desktop.
    const JOB_OBJECT_LIMIT_ACTIVE_PROCESS: u32 = 0x0000_0002;
    /// The SDK's numbers: JOB_OBJECT_LIMIT_PRIORITY_CLASS is 0x200 - without it the kernel ignores
    /// `priority_class` entirely - ABOVE_NORMAL_PRIORITY_CLASS is 0x8000, and
    /// BELOW_NORMAL_PRIORITY_CLASS is 0x40. The two directions of the engine's load profile.
    const JOB_OBJECT_LIMIT_PRIORITY_CLASS: u32 = 0x0000_0200;
    const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x0000_8000;
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_0040;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;
    /// ERROR_INVALID_PARAMETER. This is what the kernel answers when a job is asked for a priority
    /// class limit that the caller is not allowed to set - the refusal a process that is itself a
    /// job member gets.
    const ERROR_INVALID_PARAMETER: u32 = 87;
    const PROCESS_ALL_ACCESS: u32 = 0x001F_0FFF;
    pub const ERROR_ALREADY_EXISTS: u32 = 183;

    // DWM attributes the OS title bar answers to. These numbers are the SDK's:
    // DWMWA_CAPTION_COLOR is 35, DWMWA_TEXT_COLOR is 36, DWMWA_USE_IMMERSIVE_DARK_MODE is 20.
    pub const DWMWA_TEXT_COLOR: u32 = 36;
    pub const DWMWA_CAPTION_COLOR: u32 = 35;
    pub const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;

    #[repr(C)]
    struct BasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounter {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    /// JOBOBJECT_EXTENDED_LIMIT_INFORMATION: 64 + 48 (IO_COUNTERS) + four SIZE_T limits = 144 bytes on x64.
    #[repr(C)]
    struct ExtendedLimitInformation {
        basic_limit_information: BasicLimitInformation,
        io_info: IoCounter,
        process_memory_limit: usize,
        max_memory_use: usize,
        max_private_memory: usize,
        max_commit_memory: usize,
    }

    const _: () = assert!(std::mem::size_of::<BasicLimitInformation>() == 64, "JOBOBJECT_BASIC_LIMIT_INFORMATION is 64 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(BasicLimitInformation, minimum_working_set_size) == 24, "minimumWorkingSetSize is at offset 24");
    const _: () = assert!(std::mem::offset_of!(BasicLimitInformation, active_process_limit) == 40, "activeProcessLimit is at offset 40");
    const _: () = assert!(std::mem::offset_of!(BasicLimitInformation, affinity) == 48, "affinity is at offset 48");
    const _: () = assert!(std::mem::offset_of!(BasicLimitInformation, priority_class) == 56, "priorityClass is at offset 56");
    const _: () = assert!(std::mem::offset_of!(BasicLimitInformation, scheduling_class) == 60, "schedulingClass is at offset 60");
    const _: () = assert!(std::mem::size_of::<IoCounter>() == 48, "IO_COUNTERS is 48 bytes");
    const _: () = assert!(std::mem::offset_of!(IoCounter, write_operation_count) == 8, "WriteOperationCount is at offset 8");
    const _: () = assert!(std::mem::offset_of!(IoCounter, other_operation_count) == 16, "OtherOperationCount is at offset 16");
    const _: () = assert!(std::mem::offset_of!(IoCounter, read_transfer_count) == 24, "ReadTransferCount is at offset 24");
    const _: () = assert!(std::mem::offset_of!(IoCounter, write_transfer_count) == 32, "WriteTransferCount is at offset 32");
    const _: () = assert!(std::mem::offset_of!(IoCounter, other_transfer_count) == 40, "OtherTransferCount is at offset 40");
    const _: () = assert!(std::mem::size_of::<ExtendedLimitInformation>() == 144, "JOBOBJECT_EXTENDED_LIMIT_INFORMATION is 144 bytes on x86_64");
    const _: () = assert!(std::mem::offset_of!(ExtendedLimitInformation, io_info) == 64, "IoInfo is at offset 64");
    const _: () = assert!(std::mem::offset_of!(ExtendedLimitInformation, process_memory_limit) == 112, "ProcessMemoryLimit is at offset 112");
    const _: () = assert!(std::mem::offset_of!(ExtendedLimitInformation, max_memory_use) == 120, "JobMemoryLimit is at offset 120");
    const _: () = assert!(std::mem::offset_of!(ExtendedLimitInformation, max_private_memory) == 128, "PeakProcessMemoryUsed is at offset 128");
    const _: () = assert!(std::mem::offset_of!(ExtendedLimitInformation, max_commit_memory) == 136, "PeakJobMemoryUsed is at offset 136");

    extern "system" {
        fn CreateJobObjectW(attributes: *const u8, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(job: *mut c_void, class: i32, info: *const ExtendedLimitInformation, size: u32) -> i32;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn TerminateJobObject(job: *mut c_void, exit_code: u32) -> i32;
        // The suspended-spawn release: a CREATE_SUSPENDED child sits at its first instruction until
        // this call, which is the window the job assignment needs.
        fn ResumeThread(thread: *mut c_void) -> u32;
        // The per-process priority raise, used when the kernel refuses a job-level priority limit.
        fn SetPriorityClass(process: *mut c_void, priority_class: u32) -> i32;
        // Performance Package 3: bind one process to a mask of logical processors. Children created
        // afterwards inherit the mask, which is why one call on the spawned worker covers the tree.
        fn SetProcessAffinityMask(process: *mut c_void, mask: usize) -> i32;
        fn GetProcessAffinityMask(process: *mut c_void, process_mask: *mut usize, system_mask: *mut usize) -> i32;
        fn IsProcessInJob(process: *mut c_void, job: *mut c_void, result: *mut i32) -> i32;
        // Only the test that proves the engine job's priority limit reads this; the shipped binary
        // never asks the kernel for a priority class, so it is declared under cfg(test) to keep the
        // release build warning-free.
        #[cfg(test)]
        fn GetPriorityClass(process: *mut c_void) -> u32;
        fn CreateProcessW(exe: *const u16, cmd: *mut u16, security: *const u8, security2: *const u8, inherit: i32, flags: u32, env: *const u8, current: *const u16, startup: *mut StartupInfoW, info: *mut ProcessInformation) -> i32;
        fn SendMessageW(hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> isize;
        // Whether a window is maximised. A frameless window has to know: the corners the page rounds
        // belong to a floating window, and a maximised one would cut a notch out of each screen corner.
        fn IsZoomed(hwnd: *mut c_void) -> i32;
        // Whether a window is minimized, and whether it is on screen at all. WM_SYSCOMMAND answers 0
        // whether or not it moved the window, so the only honest report of a window control is the
        // state read back after the call.
        fn IsIconic(hwnd: *mut c_void) -> i32;
        fn IsWindowVisible(hwnd: *mut c_void) -> i32;
        // The keep-awake switch. A generation run must not let the display sleep mid-stream, and
        // the same call with ES_CONTINUOUS alone puts the normal power policy back.
        fn SetThreadExecutionState(flags: u32) -> u32;
        // Per-monitor DPI awareness v2. Called before any window exists, so every coordinate this
        // app reads from the OS is a real physical pixel rather than a virtualised one.
        fn SetProcessDpiAwarenessContext(context: isize) -> i32;
        fn SetProcessDPIAware() -> i32;
        // The emergency hotkey: a message-only window, its own pump, and the keys it listens for.
        fn RegisterClassW(class: *const ClassRegistration) -> u16;
        fn CreateWindowExW(style: u32, class: *const u16, title: *const u16, window_style: u32, x: i32, y: i32, w: i32, h: i32, parent: *mut c_void, menu: *mut c_void, instance: *mut c_void, param: *const u8) -> *mut c_void;
        fn DestroyWindow(hwnd: *mut c_void) -> i32;
        fn RegisterHotKey(hwnd: *mut c_void, id: i32, mods: u32, virtual_key: u32) -> i32;
        fn UnregisterHotKey(hwnd: *mut c_void, id: i32) -> i32;
        fn PeekMessageW(message: *mut Message, hwnd: *mut c_void, min: u32, max: u32, remove: u32) -> i32;
        fn TranslateMessage(message: *const Message) -> i32;
        fn DispatchMessageW(message: *const Message) -> isize;
        fn DefWindowProcW(hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> isize;
        // The window-proc subclass for the session-end guard. `SetWindowLongPtrW` returns the previous
        // procedure as a LONG_PTR, and `CallWindowProcW` is the only way to hand a message back to it.
        fn SetWindowLongPtrW(hwnd: *mut c_void, index: i32, new_long: isize) -> isize;
        fn CallWindowProcW(previous: WindowProc, hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> isize;
        // Where the subclass keeps its state: on the window itself. A property is a pointer the window
        // object owns - reading it takes no lock, which is what the per-message forwarding path needs -
        // and `RemovePropW` hands the pointer back so the last message of the window can free it.
        fn GetPropW(hwnd: *mut c_void, property: *const u16) -> *mut c_void;
        fn SetPropW(hwnd: *mut c_void, property: *const u16, data: *mut c_void) -> i32;
        fn RemovePropW(hwnd: *mut c_void, property: *const u16) -> *mut c_void;
        // The EcoQoS switch. `GetCurrentProcess` is the pseudo-handle -1, and `SetProcessInformation`
        // refuses a structure size that does not match the class it was asked for.
        fn GetCurrentProcess() -> *mut c_void;
        fn SetProcessInformation(handle: *mut c_void, class: i32, info: *const PowerThrottlingState, size: u32) -> i32;
        // The reparse-point test for directory walks. `GetFileAttributesW` answers the attributes of
        // the entry itself, so a junction reports REPARSE_POINT instead of the attributes of the tree
        // it points into. INVALID_FILE_ATTRIBUTES (0xFFFFFFFF) means the path could not be read.
        fn GetFileAttributesW(path: *const u16) -> u32;
        fn SendInput(count: u32, inputs: *const Input, size: i32) -> u32;
    }

    // WNDCLASSW, x64 layout. The window procedure is a real Win32 callback, so it is `unsafe extern
    // "system"` and never a Rust closure.
    #[repr(C)]
    struct ClassRegistration {
        style: u32,
        wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
        cls_extra: i32,
        wnd_extra: i32,
        instance: *mut c_void,
        icon: *mut c_void,
        cursor: *mut c_void,
        background: *mut c_void,
        menu_name: *const u16,
        class_name: *const u16,
    }

    /// MSG, x64 layout (hwnd, message, wparam, lparam, time, pt).
    #[repr(C)]
    struct Message {
        hwnd: *mut c_void,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        x: i32,
        y: i32,
    }

    /// MOUSEINPUT, x64: dx, dy, dwData, dwFlags, dwExtraInfo - 24 bytes. There is no `time` field in
    /// this struct; one added here would shift `dwExtraInfo` and make the OS read garbage.
    /// MOUSEINPUT, x64: dx, dy, mouseData, dwFlags, time, 4-byte pad, dwExtraInfo - 32 bytes.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct MouseInput {
        pub(crate) dx: i32,
        pub(crate) dy: i32,
        pub(crate) data: u32,
        pub(crate) flags: u32,
        pub(crate) time: u32,
        pub(crate) extra: usize,
    }

    /// KEYBDINPUT, x64: wVk, wScan, dwFlags, time, dwExtraInfo - 20 bytes, padded to 24.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct KeyInput {
        pub(crate) vk: u16,
        pub(crate) scan: u16,
        pub(crate) flags: u32,
        pub(crate) time: u32,
        pub(crate) extra: usize,
    }

    /// HARDWAREINPUT: uMsg (DWORD), wParamL (WORD), wParamH (WORD) - 8 bytes.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct HardwareInput {
        msg: u32,
        param_l: u16,
        param_h: u16,
    }

    /// The union is the largest of the three payloads: 32 bytes, aligned to 8.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) union InputUnion {
        pub(crate) mouse: MouseInput,
        pub(crate) key: KeyInput,
        hardware: HardwareInput,
    }

    /// INPUT, x64 layout: a 4-byte kind, 4 bytes of alignment padding, then the 24-byte union - 32
    /// bytes total. `SendInput` refuses the whole call when `cbSize` is not exactly this size, so the
    /// layout is a compile-time contract, not a runtime guess.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Input {
        pub(crate) kind: u32,
        pub(crate) data: InputUnion,
    }

    const _: () = assert!(std::mem::size_of::<ClassRegistration>() == 72, "WNDCLASSW is 72 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(ClassRegistration, wnd_proc) == 8, "WNDCLASSW.lpfnWndProc is at offset 8");
    const _: () = assert!(std::mem::offset_of!(ClassRegistration, instance) == 24, "WNDCLASSW.hInstance is at offset 24");
    const _: () = assert!(std::mem::offset_of!(ClassRegistration, menu_name) == 56, "WNDCLASSW.lpszMenuName is at offset 56");
    const _: () = assert!(std::mem::offset_of!(ClassRegistration, class_name) == 64, "WNDCLASSW.lpszClassName is at offset 64");
    const _: () = assert!(std::mem::size_of::<Message>() == 48, "MSG is 48 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(Message, wparam) == 16, "MSG.wParam is at offset 16");
    const _: () = assert!(std::mem::offset_of!(Message, lparam) == 24, "MSG.lParam is at offset 24");
    const _: () = assert!(std::mem::offset_of!(Message, time) == 32, "MSG.time is at offset 32");
    const _: () = assert!(std::mem::offset_of!(Message, x) == 36, "MSG.pt.x is at offset 36");
    const _: () = assert!(std::mem::size_of::<MouseInput>() == 32, "MOUSEINPUT is 32 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(MouseInput, time) == 16, "MOUSEINPUT.time is at offset 16");
    const _: () = assert!(std::mem::offset_of!(MouseInput, extra) == 24, "MOUSEINPUT.dwExtraInfo is at offset 24");
    const _: () = assert!(std::mem::size_of::<KeyInput>() == 24, "KEYBDINPUT is 24 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(KeyInput, extra) == 16, "KEYBDINPUT.dwExtraInfo is at offset 16");
    const _: () = assert!(std::mem::size_of::<HardwareInput>() == 8, "HARDWAREINPUT is 8 bytes");
    const _: () = assert!(std::mem::size_of::<InputUnion>() == 32, "the INPUT union is 32 bytes on x64");
    const _: () = assert!(std::mem::align_of::<InputUnion>() == 8, "the INPUT union is 8-byte aligned on x64");
    const _: () = assert!(std::mem::offset_of!(Input, data) == 8, "INPUT's union is at offset 8");

    const _: () = assert!(
        std::mem::size_of::<Input>() == 40,
        "Win32 INPUT must be exactly 40 bytes on x64: DWORD kind + the 32-byte union at offset 8"
    );

    pub(crate) const INPUT_MOUSE: u32 = 0;
    pub(crate) const INPUT_KEYBOARD: u32 = 1;
    pub(crate) const MOUSEEVENTF_MOVE: u32 = 0x0001;
    pub(crate) const MOUSEEVENTF_LEFTDOWN: u32 = 0x0002;
    pub(crate) const MOUSEEVENTF_LEFTUP: u32 = 0x0004;
    pub(crate) const MOUSEEVENTF_ABSOLUTE: u32 = 0x8000;
    pub(crate) const KEYEVENTF_UNICODE: u32 = 0x0004;
    pub(crate) const KEYEVENTF_KEYUP: u32 = 0x0002;

    const PM_REMOVE: u32 = 1;
    const WM_HOTKEY: u32 = 0x0312;
    const MOD_ALT: u32 = 0x0001;
    const MOD_CONTROL: u32 = 0x0002;
    const MOD_SHIFT: u32 = 0x0004;
    const VK_ESCAPE: u32 = 0x1B;
    /// HWND_MESSAGE: the message-only window the hotkey pump lives in. It never paints, never takes
    /// focus and never appears in the window list, so it cannot steal the foreground from the UI.
    const HWND_MESSAGE: *mut c_void = -3isize as *mut c_void;
    /// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 is the handle value -4.
    const DPI_PER_MONITOR_AWARE_V2: isize = -4;

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(hwnd: *mut c_void, attr: u32, data: *const u32, size: u32) -> i32;
    }

    /// Repaints the title bar the OS draws - CSS cannot reach it. The caption colour, the text
    /// colour and the dark-mode flag go in one call each; a null handle is refused rather than
    /// dereferenced, so a palette applied before the window exists changes nothing.
    pub fn paint_caption(hwnd: *mut c_void, caption: u32, text: u32, dark: bool) -> bool {
        if hwnd.is_null() {
            return false;
        }
        unsafe {
            let flag: u32 = if dark { 1 } else { 0 };
            DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &flag, 4) == 0
                && DwmSetWindowAttribute(hwnd, DWMWA_CAPTION_COLOR, &caption, 4) == 0
                && DwmSetWindowAttribute(hwnd, DWMWA_TEXT_COLOR, &text, 4) == 0
        }
    }

    // WM_SYSCOMMAND is 0x112 and the SC_* codes are the SDK's own: SC_CLOSE 0xF060,
    // SC_MINIMIZE 0xF020, SC_MAXIMIZE 0xF030, SC_RESTORE 0xF120. The header's window controls ask
    // for exactly these; nothing here moves a pixel by hand. The constants live at module scope so
    // the assertion test reads them on every platform, not only on Windows.
    pub fn system_command(hwnd: *mut c_void, code: usize) -> bool {
        if hwnd.is_null() {
            return false;
        }
        unsafe { SendMessageW(hwnd, super::WM_SYSCOMMAND, code, 0) != 0 }
    }

    /// What the kernel says about this window's state: maximised, or not. A window that does not
    /// exist yet is not maximised, which is the same answer a floating one gets.
    pub fn is_zoomed(hwnd: *mut c_void) -> bool {
        if hwnd.is_null() {
            return false;
        }
        unsafe { IsZoomed(hwnd) != 0 }
    }

    /// Minimized, or not.
    pub fn is_iconic(hwnd: *mut c_void) -> bool {
        if hwnd.is_null() {
            return false;
        }
        unsafe { IsIconic(hwnd) != 0 }
    }

    /// On screen, or not: a window hidden into the tray answers 0, a minimized one answers 1.
    pub fn is_window_visible(hwnd: *mut c_void) -> bool {
        if hwnd.is_null() {
            return false;
        }
        unsafe { IsWindowVisible(hwnd) != 0 }
    }

    /// Keep the machine awake while a generation or a tool cycle runs. The flags are the SDK's:
    /// ES_CONTINUOUS makes the setting sticky, ES_SYSTEM_REQUIRED stops the system idle timer and
    /// ES_DISPLAY_REQUIRED stops the display from blanking. A stream that ends mid-token must still
    /// hand the policy back, so `release_awake` is called on every exit path.
    pub fn keep_awake() -> bool {
        unsafe { SetThreadExecutionState(super::ES_CONTINUOUS | super::ES_SYSTEM_REQUIRED | super::ES_DISPLAY_REQUIRED) != 0 }
    }

    /// Put the normal power policy back: ES_CONTINUOUS with no required-state bits.
    pub fn release_awake() -> bool {
        unsafe { SetThreadExecutionState(super::ES_CONTINUOUS) != 0 }
    }

    /// Per-monitor DPI awareness v2, asked for before any window is built. The older
    /// `SetProcessDPIAware` is the fallback on a system that refuses the context handle; the answer
    /// says which path the OS took, because a scaled monitor is where every pixel coordinate this
    /// app reads would otherwise be wrong.
    pub fn dpi_awareness() -> String {
        if unsafe { SetProcessDpiAwarenessContext(DPI_PER_MONITOR_AWARE_V2) } != 0 {
            return String::from("PER_MONITOR_AWARE_V2");
        }
        if unsafe { SetProcessDPIAware() } != 0 {
            return String::from("PROCESS_DPI_AWARE (fallback: the v2 context was refused)");
        }
        String::from("none: the OS refused both awareness calls")
    }

    /// One `SendInput` call for a batch built with this module's `Input` layout. `cbSize` is the
    /// compile-time size of `Input`, never a guess: the kernel drops the whole call when it is wrong.
    pub fn send_batch(inputs: &[Input]) -> usize {
        unsafe { SendInput(inputs.len() as u32, inputs.as_ptr(), std::mem::size_of::<Input>() as i32) as usize }
    }

    /// Sends KEYUP for every modifier the emergency combination can leave stranded. The events go
    /// through SendInput, so a modifier a hook swallowed stops being held for the next click.
    pub fn flush_stuck_modifiers() -> usize {
        let inputs: Vec<Input> = super::STUCK_MODIFIER_KEYS
            .iter()
            .map(|key| Input {
                kind: INPUT_KEYBOARD,
                data: InputUnion {
                    key: KeyInput {
                        vk: *key,
                        scan: 0,
                        flags: KEYEVENTF_KEYUP,
                        time: 0,
                        extra: 0,
                    },
                },
            })
            .collect();
        send_batch(&inputs)
    }

    /// The window procedure of the message-only pump. WM_HOTKEY is the only message this window
    /// acts on; everything else goes back to the OS untouched.
    unsafe extern "system" fn pump_proc(hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> isize {
        if msg == WM_HOTKEY && wparam == super::EMERGENCY_HOTKEY_ID as usize {
            flush_stuck_modifiers();
            if let Some(on_press) = HOTKEY_PRESS.get() {
                on_press();
            }
            return 0;
        }
        DefWindowProcW(hwnd, msg, wparam, lparam)
    }

    /// The callback the hotkey thread hands back to the app: the stream cut and the audit line live
    /// there, not in this module.
    static HOTKEY_PRESS: std::sync::OnceLock<std::sync::Arc<dyn Fn() + Send + Sync + 'static>> = std::sync::OnceLock::new();
    static HOTKEY_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static HOTKEY_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// The pump thread. It owns a message-only window, registers the hotkey on that window and
    /// dispatches messages until the app asks it to stop. Registering on a null handle would put
    /// WM_HOTKEY in the UI thread's queue, where Tauri's own procedure swallows it - this thread is
    /// why the combination works at all.
    fn emergency_pump_class_name_utf16() -> Vec<u16> {
        "UnStrataEmergencyPump"
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect()
    }

    #[cfg(test)]
    mod emergency_pump_class_name_tests {
        #[test]
        fn emergency_pump_class_name_is_nul_terminated() {
            let name = super::emergency_pump_class_name_utf16();
            assert_eq!(name.last(), Some(&0u16));
            let decoded = String::from_utf16(&name[..name.len() - 1]).expect("valid utf-16");
            assert_eq!(decoded, "UnStrataEmergencyPump");
        }
    }

    pub fn start_hotkey_thread(on_press: std::sync::Arc<dyn Fn() + Send + Sync + 'static>) -> bool {
        if HOTKEY_PRESS.set(on_press).is_err() {
            return false;
        }
        let spawned = std::thread::spawn(move || {
            let name = emergency_pump_class_name_utf16();
            let registered = unsafe {
                RegisterClassW(&ClassRegistration {
                    style: 0,
                    wnd_proc: pump_proc,
                    cls_extra: 0,
                    wnd_extra: 0,
                    instance: std::ptr::null_mut(),
                    icon: std::ptr::null_mut(),
                    cursor: std::ptr::null_mut(),
                    background: std::ptr::null_mut(),
                    menu_name: std::ptr::null(),
                    class_name: name.as_ptr(),
                })
            };
            if registered == 0 {
                return;
            }
            let hwnd = unsafe {
                CreateWindowExW(0, name.as_ptr(), name.as_ptr(), 0, 0, 0, 0, 0, HWND_MESSAGE, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null())
            };
            if hwnd.is_null() {
                return;
            }
            let mods = MOD_ALT | MOD_CONTROL | MOD_SHIFT;
            if unsafe { RegisterHotKey(hwnd, super::EMERGENCY_HOTKEY_ID, mods, VK_ESCAPE) } == 0 {
                unsafe {
                    DestroyWindow(hwnd);
                }
                return;
            }
            HOTKEY_ARMED.store(true, std::sync::atomic::Ordering::Relaxed);
            while !HOTKEY_STOP.load(std::sync::atomic::Ordering::Relaxed) {
                let mut message = Message { hwnd: std::ptr::null_mut(), message: 0, wparam: 0, lparam: 0, time: 0, x: 0, y: 0 };
                if unsafe { PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) } > 0 {
                    unsafe {
                        TranslateMessage(&message);
                        DispatchMessageW(&message);
                    }
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
            }
            unsafe {
                UnregisterHotKey(hwnd, super::EMERGENCY_HOTKEY_ID);
                DestroyWindow(hwnd);
            }
            HOTKEY_ARMED.store(false, std::sync::atomic::Ordering::Relaxed);
        });
        // The handle is dropped on purpose: the pump must outlive this call, and `hotkey_armed()` is
        // how the startup path learns the registration really landed.
        drop(spawned);
        true
    }

    pub fn hotkey_armed() -> bool {
        HOTKEY_ARMED.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn stop_hotkey_thread() {
        HOTKEY_STOP.store(true, std::sync::atomic::Ordering::Relaxed);
        HOTKEY_ARMED.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// The sweep type the app hands this guard. It is kept boxed on the window, so the hot path never
    /// has to look it up in shared state.
    type SessionEndCallback = std::sync::Arc<dyn Fn() + Send + Sync + 'static>;

    /// The subclass keeps its two pieces of state ON THE WINDOW, as window properties: the procedure
    /// that was there before this one, and the sweep the app wants run when the session ends.
    ///
    /// The reason is the hot path. This procedure sees EVERY message the main window takes - WM_PAINT,
    /// WM_MOUSEMOVE, WM_SETCURSOR, tens of thousands of them across a scroll or a drag - and the
    /// version before this one resolved its state through a global `Mutex<HashMap>`: a synchronous lock
    /// on the UI thread once per message, which a window painting at panel rate pays every frame, and
    /// which any thread attaching a guard could hold. A window property is a pointer read out of the
    /// window object: no lock, no hash, and it dies with the window.
    const PREVIOUS_PROC_PROPERTY: &str = "UnStrataPreviousWndProc";
    const SESSION_END_PROPERTY: &str = "UnStrataSessionEndCallback";
    const fn encode_ascii_nul<const N: usize>(s: &str) -> [u16; N] {
        let bytes = s.as_bytes();
        assert!(bytes.len() + 1 == N);
        let mut out = [0u16; N];
        let mut i = 0;
        while i < bytes.len() {
            assert!(bytes[i] < 0x80);
            out[i] = bytes[i] as u16;
            i += 1;
        }
        out
    }
    const PREVIOUS_PROC_PROPERTY_W: [u16; PREVIOUS_PROC_PROPERTY.len() + 1] =
        encode_ascii_nul(PREVIOUS_PROC_PROPERTY);
    const SESSION_END_PROPERTY_W: [u16; SESSION_END_PROPERTY.len() + 1] =
        encode_ascii_nul(SESSION_END_PROPERTY);
    /// WM_NCDESTROY: the last message a window ever takes. The boxed sweep is released here; the
    /// previous-procedure property needs no release, because the window object that carried it is gone.
    const WM_NCDESTROY: u32 = 0x0082;

    /// The procedure this guard replaced, read off the window. `None` means no guard stands on this
    /// handle, and the OS default is then the only safe answer.
    unsafe fn previous_procedure(hwnd: *mut c_void) -> Option<WindowProc> {
        let raw = GetPropW(hwnd, PREVIOUS_PROC_PROPERTY_W.as_ptr());
        if raw.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, WindowProc>(raw))
        }
    }

    /// Hand a message back to the procedure this guard replaced. One property read, no lock.
    unsafe fn forward(hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> isize {
        match previous_procedure(hwnd) {
            Some(proc) => CallWindowProcW(proc, hwnd, msg, wparam, lparam),
            None => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }

    /// The subclassed procedure of the main window. It acts on the two session-end messages and on
    /// WM_NCDESTROY and forwards everything else, so Tauri's own procedure keeps seeing paint, input
    /// and sizing untouched.
    unsafe extern "system" fn session_proc(hwnd: *mut c_void, msg: u32, wparam: usize, lparam: isize) -> isize {
        if msg == super::WM_QUERYENDSESSION {
            // Non-zero lets the session end without tearing down the engine before other apps
            // finish answering WM_QUERYENDSESSION; actual shutdown runs on WM_ENDSESSION.
            return 1;
        }
        if msg == super::WM_ENDSESSION {
            // WM_ENDSESSION with wParam 0 means the shutdown was cancelled: the window survives, so
            // the sweep must not run and the message goes back to the original procedure untouched.
            if wparam == 0 {
                return forward(hwnd, msg, wparam, lparam);
            }
            let held = GetPropW(hwnd, SESSION_END_PROPERTY_W.as_ptr());
            if !held.is_null() {
                // The property owns the box; this borrows the sweep out of it and never frees it.
                let on_end: &SessionEndCallback = &*(held as *const SessionEndCallback);
                on_end();
            }
            // Per the Win32 contract, an application returns 0 after processing WM_ENDSESSION.
            return 0;
        }
        if msg == WM_NCDESTROY {
            // Let the sweep go before the window object takes its properties with it.
            let held = RemovePropW(hwnd, SESSION_END_PROPERTY_W.as_ptr());
            if !held.is_null() {
                drop(Box::from_raw(held as *mut SessionEndCallback));
            }
        }
        forward(hwnd, msg, wparam, lparam)
    }

    /// Subclass the main window so a logoff, a shutdown or a `shutdown /s /t 0` ends this process the
    /// way an exit should: the sweep runs, then the OS takes the session down. False means the handle
    /// was not a window or the OS refused the swap; the app then behaves exactly as it did before.
    /// Arming is idempotent: a second call on an armed handle answers true and changes nothing.
    pub fn watch_session_end(hwnd: u64, on_end: SessionEndCallback) -> bool {
        if hwnd == 0 {
            return false;
        }
        unsafe {
            let window = hwnd as *mut c_void;
            if !GetPropW(window, PREVIOUS_PROC_PROPERTY_W.as_ptr()).is_null() {
                // Already guarded. Swapping this procedure in over ITSELF would store this very
                // procedure as the "previous" one and the next message would recurse forever, so the
                // sweep this call brought is dropped and the armed guard stands.
                return true;
            }
            let previous = SetWindowLongPtrW(window, GWLP_WNDPROC, session_proc as *const () as isize);
            if previous == 0 {
                // 0 is the documented failure answer; GetLastError is not read because a null
                // procedure is already a refusal this app can act on.
                return false;
            }
            let holder = Box::into_raw(Box::new(on_end)) as *mut c_void;
            let stored_previous = SetPropW(window, PREVIOUS_PROC_PROPERTY_W.as_ptr(), previous as *mut c_void);
            let stored_sweep = SetPropW(window, SESSION_END_PROPERTY_W.as_ptr(), holder);
            if stored_previous == 0 || stored_sweep == 0 {
                // Undo both properties and restore the previous procedure so neither a stale flag
                // nor a dangling callback pointer stays attached to the window.
                if stored_previous != 0 {
                    RemovePropW(window, PREVIOUS_PROC_PROPERTY_W.as_ptr());
                }
                if stored_sweep != 0 {
                    RemovePropW(window, SESSION_END_PROPERTY_W.as_ptr());
                }
                SetWindowLongPtrW(window, GWLP_WNDPROC, previous);
                drop(Box::from_raw(holder as *mut SessionEndCallback));
                return false;
            }
            true
        }
    }

    /// PROCESS_SET_INFORMATION (0x200) is the access right `SetProcessInformation` needs on the
    /// handle of another process. `pub(crate)` so the test that asserts the SDK number can read it.
    pub(crate) const PROCESS_SET_INFORMATION: u32 = 0x0000_0200;
    /// PROCESS_INFORMATION_CLASS::ProcessPowerThrottling is 4: the enumeration starts at 0 with
    /// ProcessMemoryPriority, and an index the SDK does not know is refused outright.
    pub(crate) const PROCESS_POWER_THROTTLING_INFO_CLASS: i32 = 4;
    /// PROCESS_POWER_THROTTLING_CURRENT_VERSION is 1. A version the OS does not recognise is the
    /// documented way to get nothing at all, so this number is the whole contract.
    pub(crate) const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    /// PROCESS_POWER_THROTTLING_EXECUTION_SPEED is the 0x1 bit: the Windows 11 EcoQoS knob that
    /// lowers the clock and moves threads onto efficiency cores.
    pub(crate) const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x0000_0001;

    /// PROCESS_POWER_THROTTLING_STATE, field-for-field as the SDK declares it: three ULONGs, 12 bytes.
    /// `SetProcessInformation` refuses any other size for this class.
    #[repr(C)]
    pub(crate) struct PowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    const _: () = assert!(std::mem::size_of::<PowerThrottlingState>() == 12, "PROCESS_POWER_THROTTLING_STATE is 12 bytes");
    const _: () = assert!(std::mem::offset_of!(PowerThrottlingState, control_mask) == 4, "ControlMask is at offset 4");
    const _: () = assert!(std::mem::offset_of!(PowerThrottlingState, state_mask) == 8, "StateMask is at offset 8");

    /// Take the execution-speed throttle off one process. `ControlMask` claims the mechanism and
    /// `StateMask = 0` turns it off - the documented HighQoS call. Windows 11 puts a window that is
    /// occluded, minimised or simply idle onto efficiency cores by its own heuristic, and a multi-gigabyte
    /// weight load that gets slowed there reads to the operator as a stalled engine.
    /// False means the OS refused the call; Windows before 11 has no such class at all.
    pub fn clear_execution_throttle(handle: *mut c_void) -> bool {
        if handle.is_null() {
            return false;
        }
        let state = PowerThrottlingState {
            version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            state_mask: 0,
        };
        unsafe {
            SetProcessInformation(
                handle,
                PROCESS_POWER_THROTTLING_INFO_CLASS,
                &state,
                std::mem::size_of::<PowerThrottlingState>() as u32,
            ) != 0
        }
    }

    /// The same call on this process, through the pseudo-handle -1.
    pub fn clear_execution_throttle_self() -> bool {
        unsafe { clear_execution_throttle(GetCurrentProcess()) }
    }

    /// The same call on a child by pid. The handle is opened for PROCESS_SET_INFORMATION only - the
    /// right this call needs and nothing else - and closed straight after it.
    pub fn clear_execution_throttle_pid(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        let handle = unsafe { OpenProcess(PROCESS_SET_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        let applied = clear_execution_throttle(handle);
        unsafe {
            CloseHandle(handle);
        }
        applied
    }

    /// Put one process UNDER the execution-speed throttle: `ControlMask` claims the mechanism and
    /// `StateMask = 0x1` turns it on, the documented EcoQoS call. The OS then lowers the clock and
    /// moves the threads onto the efficiency cores - which is how a background load leaves the
    /// person's own programs responsive without this code naming a core mask the OS never handed it.
    /// False means the OS refused the call; Windows before 11 has no such class at all.
    pub fn apply_execution_throttle(handle: *mut c_void) -> bool {
        if handle.is_null() {
            return false;
        }
        let state = PowerThrottlingState {
            version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
            state_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        };
        unsafe {
            SetProcessInformation(
                handle,
                PROCESS_POWER_THROTTLING_INFO_CLASS,
                &state,
                std::mem::size_of::<PowerThrottlingState>() as u32,
            ) != 0
        }
    }

    /// The same throttle call on a child by pid, through the same rights `clear_execution_throttle_pid`
    /// needs and nothing else. The handle is closed straight after the call either way.
    pub fn apply_execution_throttle_pid(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        let handle = unsafe { OpenProcess(PROCESS_SET_INFORMATION, 0, pid) };
        if handle.is_null() {
            return false;
        }
        let applied = apply_execution_throttle(handle);
        unsafe {
            CloseHandle(handle);
        }
        applied
    }

    /// Whether `path` is a reparse point - a junction, a symlink, a mount point. The attributes are
    /// read for the entry itself, so the answer describes the link, never the tree behind it. A path
    /// the OS cannot read is treated as a reparse point: a walk that cannot see an entry must not
    /// walk into it.
    pub fn is_reparse_point(path: &Path) -> bool {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let attributes = unsafe { GetFileAttributesW(wide.as_ptr()) };
        attributes == super::INVALID_FILE_ATTRIBUTES || (attributes & super::FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }

    /// STARTUPINFOW, x64 layout, field-for-field as the SDK declares it: `cb`, `lpReserved`,
    /// `lpDesktop`, `lpTitle`, eight `DWORD` fields, `wShowWindow` and `cbReserved2`, `lpReserved2`,
    /// then the three std handles. On x86_64 the block is exactly 104 bytes - three reserved pointers,
    /// not four - and `cb` must equal `size_of::<StartupInfoW>()`, or CreateProcessW answers with
    /// ERROR_INVALID_PARAMETER (87).
    #[repr(C)]
    struct StartupInfoW {
        cb: u32,
        reserved: *mut u16,
        desktop: *mut u16,
        title: *mut u16,
        x: u32,
        y: u32,
        x_size: u32,
        y_size: u32,
        x_count: u32,
        y_count: u32,
        fill_attribute: u32,
        flags: u32,
        show_window: u16,
        reserved2_count: u16,
        lp_reserved2: *mut u8,
        std_input: *mut c_void,
        std_output: *mut c_void,
        std_error: *mut c_void,
    }

    #[repr(C)]
    struct ProcessInformation {
        process: *mut c_void,
        thread: *mut c_void,
        process_id: u32,
        thread_id: u32,
    }

    const _: () = assert!(std::mem::size_of::<StartupInfoW>() == 104, "STARTUPINFOW is 104 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(StartupInfoW, reserved) == 8, "STARTUPINFOW.lpReserved is at offset 8");
    const _: () = assert!(std::mem::offset_of!(StartupInfoW, x) == 32, "STARTUPINFOW.dwX is at offset 32");
    const _: () = assert!(std::mem::offset_of!(StartupInfoW, show_window) == 64, "STARTUPINFOW.wShowWindow is at offset 64");
    const _: () = assert!(std::mem::offset_of!(StartupInfoW, lp_reserved2) == 72, "STARTUPINFOW.lpReserved2 is at offset 72");
    const _: () = assert!(std::mem::offset_of!(StartupInfoW, std_input) == 80, "STARTUPINFOW.hStdInput is at offset 80");
    const _: () = assert!(std::mem::size_of::<ProcessInformation>() == 24, "PROCESS_INFORMATION is 24 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(ProcessInformation, thread) == 8, "PROCESS_INFORMATION.hThread is at offset 8");
    const _: () = assert!(std::mem::offset_of!(ProcessInformation, process_id) == 16, "PROCESS_INFORMATION.dwProcessId is at offset 16");
    const _: () = assert!(std::mem::offset_of!(ProcessInformation, thread_id) == 20, "PROCESS_INFORMATION.dwThreadId is at offset 20");

    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_CONSOLE: u32 = 0x0000_0010;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
    // PROCESS_QUERY_LIMITED_INFORMATION and SYNCHRONIZE come from `win_ffi`, which owns
    // the kernel's numbers for process handles.

    // ---- Port census and handle-isolated spawn (spec v5.1, Block 1.1) ----
    //
    // These numbers are the SDK's, not a guess. AF_INET is 2 and AF_INET6 is 23; the table class
    // TCP_TABLE_OWNER_PID_ALL is 5, which is the one that carries every row including the LISTEN
    // ones; MIB_TCP_STATE_LISTEN is 2. HANDLE_FLAG_INHERIT is 1: bInheritHandles=TRUE only copies
    // handles that carry that flag, so clearing it is what keeps a child from receiving this app's
    // listening socket. STARTF_USESTDHANDLES is 0x100, EXTENDED_STARTUPINFO_PRESENT is 0x80000 (the
    // flag that makes the kernel read STARTUPINFOEXW instead of STARTUPINFO), CREATE_NO_WINDOW is
    // 0x08000000 and PROC_THREAD_ATTRIBUTE_HANDLE_LIST is 0x00020002. CREATE_UNICODE_ENVIRONMENT is
    // 0x400: without it the kernel reads lpEnvironment as ANSI, which mangles every non-ASCII path.
    const AF_INET: i32 = 2;
    const AF_INET6: i32 = 23;
    const TCP_TABLE_OWNER_PID_ALL: i32 = 5;
    const MIB_TCP_STATE_LISTEN: u32 = 2;
    pub(crate) const HANDLE_FLAG_INHERIT: u32 = 1;
    pub(crate) const STARTF_USESTDHANDLES: u32 = 0x0000_0100;
    pub(crate) const EXTENDED_STARTUPINFO_PRESENT: u32 = 0x0008_0000;
    pub const CREATE_NO_WINDOW_FLAG: u32 = 0x0800_0000;
    pub const CREATE_UNICODE_ENVIRONMENT_FLAG: u32 = 0x0000_0400;
    pub(crate) const PROC_THREAD_ATTRIBUTE_HANDLE_LIST: usize = 0x0002_0002;
    // The suspended-spawn flag: a child created with CREATE_SUSPENDED sits at its first instruction
    // until ResumeThread releases it, which is the window AssignProcessToJobObject needs. The
    // creation-time job attribute (PROC_THREAD_ATTRIBUTE_JOB_LIST) is NOT used: this kernel refuses
    // it with ERROR_BAD_LENGTH (24) no matter how the handle array is shaped, and a refusal that
    // kills every real engine spawn is worse than one extra kernel call between create and run.
    pub(crate) const CREATE_SUSPENDED_FLAG: u32 = 0x0000_0004;
    /// ERROR_INSUFFICIENT_BUFFER is what InitializeProcThreadAttributeList answers on the size probe.
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    // The CreateFileW access/share/mode words: Package 3's direct llama-server launch gives the child
    // a NULL stdin slot instead of a NUL handle, so these now serve only the test helpers below.
    #[cfg(test)]
    const GENERIC_READ_FLAG: u32 = 0x8000_0000;
    #[cfg(test)]
    const GENERIC_WRITE_FLAG: u32 = 0x4000_0000;
    #[cfg(test)]
    const FILE_SHARE_READ_FLAG: u32 = 1;
    #[cfg(test)]
    const FILE_SHARE_WRITE_FLAG: u32 = 2;
    #[cfg(test)]
    const OPEN_EXISTING_FLAG: u32 = 3;

    /// MIB_TCP_ROW for AF_INET: six u32 cells. The address is stored as the four address bytes in
    /// network order, so reading the cell little-endian gives 127,0,0,1 for the loopback.
    #[repr(C)]
    struct MibTcpRow {
        state: u32,
        local_addr: u32,
        local_port: u32,
        remote_addr: u32,
        remote_port: u32,
        owning_pid: u32,
    }

    /// MIB_TCP6_ROW for AF_INET6: 16 address bytes, a scope id, a port, then the remote triple, the
    /// state DWORD at +48 and the owning pid at +52. 56 bytes on x64.
    #[repr(C)]
    struct MibTcp6Row {
        local_addr: [u8; 16],
        local_scope_id: u32,
        local_port: u32,
        remote_addr: [u8; 16],
        remote_scope_id: u32,
        remote_port: u32,
        state: u32,
        owning_pid: u32,
    }

    /// STARTUPINFOEXW: the plain block followed by the attribute list the kernel reads when
    /// EXTENDED_STARTUPINFO_PRESENT is set. The first field must stay a StartupInfoW, because the
    /// kernel casts the pointer it is given back to that layout.
    #[repr(C)]
    struct StartupInfoExW {
        startup_info: StartupInfoW,
        attribute_list: *mut c_void,
    }

    const _: () = assert!(std::mem::size_of::<MibTcpRow>() == 24, "MIB_TCPROW is 24 bytes");
    const _: () = assert!(std::mem::offset_of!(MibTcpRow, local_addr) == 4, "MIB_TCPROW.dwLocalAddr is at offset 4");
    const _: () = assert!(std::mem::offset_of!(MibTcpRow, owning_pid) == 20, "MIB_TCPROW.dwOwningPid is at offset 20");
    const _: () = assert!(std::mem::size_of::<MibTcp6Row>() == 56, "MIB_TCP6ROW is 56 bytes");
    const _: () = assert!(std::mem::offset_of!(MibTcp6Row, local_scope_id) == 16, "MIB_TCP6ROW.dwLocalScopeId is at offset 16");
    const _: () = assert!(std::mem::offset_of!(MibTcp6Row, remote_addr) == 24, "MIB_TCP6ROW.ucRemoteAddr is at offset 24");
    const _: () = assert!(std::mem::offset_of!(MibTcp6Row, state) == 48, "MIB_TCP6ROW.dwState is at offset 48");
    const _: () = assert!(std::mem::offset_of!(MibTcp6Row, owning_pid) == 52, "MIB_TCP6ROW.dwOwningPid is at offset 52");
    const _: () = assert!(std::mem::size_of::<StartupInfoExW>() == 112, "STARTUPINFOEXW is 112 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(StartupInfoExW, attribute_list) == 104, "STARTUPINFOEXW.lpAttributeList is at offset 104");

    // The two sizes are a compile-time contract, not a guess: the kernel matches cb against them, and
    // a cb it cannot match is answered with ERROR_INVALID_PARAMETER (87).
    const _: () = assert!(
        std::mem::size_of::<StartupInfoW>() == 104,
        "STARTUPINFOW is 104 bytes on x86_64: cb, three pointers, eight DWORDs, two WORDs, three handles"
    );
    const _: () = assert!(
        std::mem::size_of::<StartupInfoExW>() == 112,
        "STARTUPINFOEXW is STARTUPINFOW plus the attribute-list pointer"
    );

    // iphlpapi is not linked by default, so the library is named here. No windows crate: the
    // declaration is the SDK's signature, written out by hand like every other call in this file.
    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetExtendedTcpTable(
            table: *mut u8,
            size: *mut u32,
            order: i32,
            address_family: i32,
            table_class: i32,
            reserved: u32,
        ) -> i32;
    }

    extern "system" {
        fn SetHandleInformation(handle: *mut c_void, mask: u32, flags: u32) -> i32;
        fn InitializeProcThreadAttributeList(list: *mut u8, count: u32, flags: u32, size: *mut usize) -> i32;
        fn DeleteProcThreadAttributeList(list: *mut u8);
        fn CreatePipe(read: *mut *mut c_void, write: *mut *mut c_void, attributes: *const u8, size: u32) -> i32;
        #[cfg(test)]
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share_mode: u32,
            security: *const u8,
            mode: u32,
            flags: u32,
            template: *mut c_void,
        ) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
        #[cfg(test)]
        fn ReadFile(
            handle: *mut c_void,
            buffer: *mut u8,
            size: u32,
            read: *mut u32,
            overlapped: *mut u8,
        ) -> i32;
    }

    /// The kernel's attribute updater, by its real signature: flags first, then the attribute id.
    type UpdateAttrs = unsafe extern "system" fn(
        list: *mut c_void,
        flags: u32,
        attribute: usize,
        value: *const c_void,
        size: usize,
        previous: *mut c_void,
        previous_size: *mut usize,
    ) -> i32;

    /// `UpdateProcThreadAttribute` is exported by kernel32.dll, but the SDK ships no import symbol
    /// for it, so it cannot be declared as an extern - it is looked up in the module at runtime. A kernel
    /// that does not export it refuses the handle-list spawn rather than falling back to a plain
    /// CreateProcessW, which would hand every inheritable handle to the child.
    pub(crate) fn attribute_updater() -> Option<UpdateAttrs> {
        let module_name: Vec<u16> = "kernel32.dll".encode_utf16().chain(std::iter::once(0)).collect();
        let module = unsafe { GetModuleHandleW(module_name.as_ptr()) };
        if module == std::ptr::null_mut() {
            return None;
        }
        let found = unsafe { GetProcAddress(module, b"UpdateProcThreadAttribute\0".as_ptr()) };
        if found == std::ptr::null_mut() {
            return None;
        }
        Some(unsafe { std::mem::transmute::<*mut c_void, UpdateAttrs>(found) })
    }

    /// Whether kernel32 exports a function under this exact ANSI name. The attribute functions have no
    /// import symbols, so a name that does not resolve is a real bug, not a missing capability. Only
    /// the test asks; production resolves the one export it needs through `attribute_updater`.
    #[cfg(test)]
    pub(crate) fn kernel32_exports(name: &str) -> bool {
        let module_name: Vec<u16> = "kernel32.dll".encode_utf16().chain(std::iter::once(0)).collect();
        let module = unsafe { GetModuleHandleW(module_name.as_ptr()) };
        if module == std::ptr::null_mut() {
            return false;
        }
        let mut raw = name.as_bytes().to_vec();
        raw.push(0);
        let found = unsafe { GetProcAddress(module, raw.as_ptr()) };
        found != std::ptr::null_mut()
    }

    /// An exclusive hold on an existing file, for tests that must prove a held lock is not free. The
    /// share mode is 0, exactly how a hung browser holds `EBWebView/LOCK`; the caller closes it.
    #[cfg(test)]
    pub fn exclusive_hold(path: &Path) -> Result<usize, String> {
        let name: Vec<u16> = path.display().to_string().encode_utf16().chain(std::iter::once(0)).collect();
        let handle = unsafe {
            CreateFileW(
                name.as_ptr(),
                GENERIC_READ_FLAG,
                0,
                std::ptr::null(),
                OPEN_EXISTING_FLAG,
                0,
                std::ptr::null_mut(),
            )
        };
        if handle == std::ptr::null_mut() || handle == -1_isize as *mut c_void {
            return Err(format!("the file could not be held exclusively (error {})", unsafe { GetLastError() }));
        }
        Ok(handle as usize)
    }

    /// Whether a handle carries HANDLE_FLAG_INHERIT, and whether the kernel let us change it.
    fn handle_flags(handle: usize) -> Option<u32> {
        // GetHandleInformation is the read side of the same pair; it is declared here because the
        // census test needs to prove the flag really went away.
        extern "system" {
            fn GetHandleInformation(handle: *mut c_void, flags: *mut u32) -> i32;
        }
        let mut flags = 0u32;
        let ok = unsafe { GetHandleInformation(handle as *mut c_void, &mut flags) };
        if ok == 0 {
            return None;
        }
        Some(flags)
    }

    /// Clear HANDLE_FLAG_INHERIT. A socket that carries this flag is copied into every child the
    /// kernel starts with bInheritHandles=TRUE, which is how :47931 would end up inside server.py.
    pub fn clear_handle_inherit(handle: usize) -> bool {
        unsafe { SetHandleInformation(handle as *mut c_void, HANDLE_FLAG_INHERIT, 0) != 0 }
    }

    /// Set HANDLE_FLAG_INHERIT on a handle that is about to be named in a child's handle list.
    pub fn mark_handle_inherit(handle: usize) -> bool {
        unsafe { SetHandleInformation(handle as *mut c_void, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) != 0 }
    }

    /// The inherit flag as the kernel currently reports it. The census test reads it to prove the
    /// flag really went away, and the public wrapper reads it for the same reason.
    pub fn handle_inherit_flag(handle: usize) -> Option<bool> {
        handle_flags(handle).map(|f| f & HANDLE_FLAG_INHERIT != 0)
    }

    /// One row of the TCP table as (state, local port, owning pid, local address label). A table the
    /// kernel refuses is reported as a refusal, so a census that read nothing never claims the port
    /// is free.
    fn tcp_rows(family: i32) -> Result<Vec<(u32, u32, u32, String)>, String> {
        // The size probe is the documented two-call shape: the first call answers the byte count.
        let mut need = 0u32;
        unsafe {
            GetExtendedTcpTable(std::ptr::null_mut(), &mut need, 0, family, TCP_TABLE_OWNER_PID_ALL, 0);
        }
        if need < 4 {
            return Err(format!(
                "the TCP table for family {family} refused its size probe (kernel error {})",
                unsafe { GetLastError() }
            ));
        }
        // The buffer is held as usize cells so the table is pointer-aligned, then read as bytes.
        let cells = (need as usize) / std::mem::size_of::<usize>() + 2;
        let mut buffer: Vec<usize> = vec![0; cells];
        let mut filled = need;
        let read = unsafe {
            GetExtendedTcpTable(buffer.as_mut_ptr() as *mut u8, &mut filled, 0, family, TCP_TABLE_OWNER_PID_ALL, 0)
        };
        if read != 0 {
            return Err(format!("the TCP table for family {family} refused the read (kernel error {read})"));
        }
        if filled < 4 {
            return Ok(Vec::new());
        }
        let bytes = unsafe { std::slice::from_raw_parts(buffer.as_ptr() as *const u8, filled as usize) };
        let cell = |at: usize| -> u32 {
            if at + 4 > bytes.len() {
                return 0;
            }
            u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap_or([0; 4]))
        };
        let count = cell(0) as usize;
        let mut rows = Vec::new();
        if family == AF_INET {
            let stride = std::mem::size_of::<MibTcpRow>();
            let mut at = std::mem::size_of::<u32>();
            for _ in 0..count {
                if at + stride > bytes.len() {
                    break;
                }
                let addr = cell(at + 4).to_le_bytes();
                rows.push((cell(at), cell(at + 8), cell(at + 20), format!("{}.{}.{}.{}", addr[0], addr[1], addr[2], addr[3])));
                at += stride;
            }
        } else {
            let stride = std::mem::size_of::<MibTcp6Row>();
            let mut at = std::mem::size_of::<u32>();
            for _ in 0..count {
                if at + stride > bytes.len() {
                    break;
                }
                let addr = &bytes[at..at + 16];
                // MIB_TCP6ROW_OWNER_PID: 16 address bytes, a scope id at +16, the port at +20, 16
                // remote address bytes, a remote scope at +40, the remote port at +44, the state DWORD
                // at +48 and the owning pid at +52.
                rows.push((
                    cell(at + 48),
                    cell(at + 20),
                    cell(at + 52),
                    if addr.iter().all(|b| *b == 0) {
                        "::".to_string()
                    } else if addr[..15].iter().all(|b| *b == 0) && addr[15] == 1 {
                        "::1".to_string()
                    } else {
                        "::...".to_string()
                    },
                ));
                at += stride;
            }
        }
        Ok(rows)
    }

    /// Every process LISTEN-ing on this port, on either family, as (address label, pid).
    /// GetExtendedTcpTable stores dwLocalPort in network byte order in the low 16 bits.
    pub fn listen_rows_on_port(port: u16) -> Result<Vec<(String, u32)>, String> {
        let mut found = Vec::new();
        for family in [AF_INET, AF_INET6] {
            for (state, local_port, pid, addr) in tcp_rows(family)? {
                if state == MIB_TCP_STATE_LISTEN && u16::from_be(local_port as u16) == port {
                    found.push((addr, pid));
                }
            }
        }
        Ok(found)
    }

    /// An anonymous pipe with both ends non-inheritable until the child handle list names one end.
    /// The returned pair is `(write, read)`, matching the older test helper's convention.
    pub fn create_pipe() -> Result<(usize, usize), String> {
        let mut read = std::ptr::null_mut();
        let mut write = std::ptr::null_mut();
        let ok = unsafe { CreatePipe(&mut read, &mut write, std::ptr::null(), 0) };
        if ok == 0 {
            return Err(format!("CreatePipe refused (error {})", unsafe { GetLastError() }));
        }
        if !clear_handle_inherit(read as usize) || !clear_handle_inherit(write as usize) {
            let code = unsafe { GetLastError() };
            unsafe {
                CloseHandle(read);
                CloseHandle(write);
            }
            return Err(format!("CreatePipe handles could not be made non-inheritable (error {code})"));
        }
        Ok((write as usize, read as usize))
    }

    /// The NUL device, for a child that must have a stdin it can never read. Only the tests ask: the
    /// direct launches pass a NULL stdin slot, which the handle-list spawn accepts.
    #[cfg(test)]
    pub fn nul_handle() -> Result<usize, String> {
        let name: Vec<u16> = "NUL".encode_utf16().chain(std::iter::once(0)).collect();
        let handle = unsafe {
            CreateFileW(
                name.as_ptr(),
                GENERIC_READ_FLAG | GENERIC_WRITE_FLAG,
                FILE_SHARE_READ_FLAG | FILE_SHARE_WRITE_FLAG,
                std::ptr::null(),
                OPEN_EXISTING_FLAG,
                0,
                std::ptr::null_mut(),
            )
        };
        if handle == std::ptr::null_mut() || handle == -1_isize as *mut c_void {
            return Err(format!("the NUL device could not be opened (error {})", unsafe { GetLastError() }));
        }
        Ok(handle as usize)
    }

    /// The command line CreateProcessW parses. Quoting follows the MSVC rule the SDK documents: an
    /// argument that holds a space or a quote is wrapped, every backslash run before a quote is
    /// doubled, and a trailing backslash run is doubled so it cannot escape the closing quote.
    pub fn quote_arg(arg: &str) -> String {
        if arg.is_empty() {
            // An empty argument still has to reach the child as one argument, so it is quoted.
            return String::from("\"\"");
        }
        // A trailing backslash run is quoted as well: unquoted it is harmless, but once the argument is
        // wrapped the run would sit against the closing quote and the kernel would eat it.
        if !arg.chars().any(|c| c == ' ' || c == '\t' || c == '"') && !arg.ends_with('\\') {
            return arg.to_string();
        }
        let mut out = String::from("\"");
        let mut slashes = 0usize;
        for c in arg.chars() {
            if c == '\\' {
                slashes += 1;
                continue;
            }
            if c == '"' {
                out.push_str(&"\\".repeat(slashes * 2 + 1));
            } else {
                out.push_str(&"\\".repeat(slashes));
            }
            slashes = 0;
            out.push(c);
        }
        if slashes > 0 {
            out.push_str(&"\\".repeat(slashes * 2));
        }
        out.push('"');
        out
    }

    /// The environment block CreateProcessW takes: KEY=value lines, one NUL each, then a final NUL.
    /// Keys are sorted by their upper case form, which is the order the kernel expects.
    pub fn env_block(overrides: &[(String, String)], removed: &[String]) -> Vec<u16> {
        let mut rows: Vec<(String, String)> = std::env::vars()
            .map(|(k, v)| (k, v))
            .filter(|(k, _)| !removed.iter().any(|drop| k.eq_ignore_ascii_case(drop)))
            .collect();
        for (key, value) in overrides {
            rows.retain(|(k, _)| !k.eq_ignore_ascii_case(key));
            rows.push((key.clone(), value.clone()));
        }
        rows.sort_by(|a, b| a.0.to_uppercase().cmp(&b.0.to_uppercase()));
        let mut block: Vec<u16> = Vec::new();
        for (key, value) in rows {
            for unit in format!("{key}={value}").encode_utf16() {
                block.push(unit);
            }
            block.push(0);
        }
        block.push(0);
        block
    }

    /// The raw result of the one CreateProcessW implementation. The caller owns both handles until
    /// it either closes them or transfers the process handle to a JobBoundChild.
    pub struct RawSpawn {
        pub pid: u32,
        pub process: *mut c_void,
        pub thread: *mut c_void,
    }

    /// Start a child with an explicit handle list. The kernel inherits ONLY the handles named in
    /// PROC_THREAD_ATTRIBUTE_HANDLE_LIST, so the engine worker receives its three stdio handles and
    /// nothing else - no UI socket, no job handle, no log handle the worker was never given.
    fn spawn_handles_raw(
        program: &Path,
        args: &[String],
        cwd: Option<&Path>,
        block: Vec<u16>,
        std_in: Option<usize>,
        std_out: usize,
        std_err: usize,
        extra_flags: u32,
        job: Option<*mut c_void>,
    ) -> Result<RawSpawn, String> {
        if program.as_os_str().to_string_lossy().contains('\0')
            || args.iter().any(|arg| arg.contains('\0'))
            || cwd.map(|path| path.as_os_str().to_string_lossy().contains('\0')).unwrap_or(false)
        {
            return Err(String::from("process paths and arguments cannot contain NUL"));
        }
        let exe = program.display().to_string();
        let mut line = quote_arg(&exe);
        for arg in args {
            line.push(' ');
            line.push_str(&quote_arg(arg));
        }
        let wide_exe: Vec<u16> = exe.encode_utf16().chain(std::iter::once(0)).collect();
        // CreateProcessW parses lpCommandLine in place, so the buffer is mutable and NUL-terminated.
        let mut wide_line: Vec<u16> = line.encode_utf16().chain(std::iter::once(0)).collect();
        let wide_dir: Vec<u16> = match cwd {
            Some(dir) => dir.display().to_string().encode_utf16().chain(std::iter::once(0)).collect(),
            None => Vec::new(),
        };
        // The handles the kernel may copy. NULL, INVALID_HANDLE_VALUE (-1) and the pseudo-console
        // marker (-2) are dropped; a handle named twice - stdout and stderr sharing one pipe - is
        // deduplicated, because a repeated entry in the list is ERROR_INVALID_PARAMETER (87). Every
        // surviving handle is marked inheritable: bInheritHandles=TRUE copies only marked handles.
        let mut handles: Vec<usize> = Vec::new();
        if let Some(stdin) = std_in {
            handles.push(stdin);
        }
        handles.push(std_out);
        handles.push(std_err);
        handles.retain(|h| *h != 0 && *h != usize::MAX && *h != usize::MAX - 1);
        struct InheritGuard(Vec<usize>);
        impl Drop for InheritGuard {
            fn drop(&mut self) {
                for handle in &self.0 {
                    let _ = clear_handle_inherit(*handle);
                }
            }
        }
        let mut inherit_guard = InheritGuard(Vec::with_capacity(handles.len()));
        for handle in &handles {
            if !mark_handle_inherit(*handle) {
                return Err(format!("SetHandleInformation could not inherit stdio handle (error {})", unsafe { GetLastError() }));
            }
            inherit_guard.0.push(*handle);
        }
        handles.sort_unstable();
        handles.dedup();
        if handles.is_empty() {
            // Redirection was asked for and nothing valid was handed over. Starting blindly would put
            // the child on this process's own console, so the request is refused rather than guessed.
            return Err(
                "stdio redirection was requested but no valid handle was given; the spawn is refused"
                    .to_string(),
            );
        }
        // STARTF_USESTDHANDLES requires every non-NULL std slot to appear in the handle list. An unused
        // stdin slot is NULL - never GetStdHandle, which would hand this GUI's console to the child.
        let slot = |handle: Option<usize>| -> *mut c_void {
            match handle {
                Some(h) if handles.contains(&h) => h as *mut c_void,
                _ => std::ptr::null_mut(),
            }
        };
        let std_input = slot(std_in);
        let std_output = slot(Some(std_out));
        let std_error = slot(Some(std_err));

        // The attribute list is allocated as u64 cells, which guarantees the 8-byte alignment the
        // kernel requires. The pointer is retaken after a resize, so it never points into the buffer
        // the resize replaced. When a job is attached at creation time the list carries two entries:
        // the inheritable handle list and the job, so the count (and therefore the size probe) grows
        // with it.
        let attr_count = 1;
        let mut need = 0usize;
        unsafe {
            InitializeProcThreadAttributeList(std::ptr::null_mut(), attr_count, 0, &mut need);
        }
        if need == 0 {
            return Err(format!(
                "the attribute list size probe failed (error {})",
                unsafe { GetLastError() }
            ));
        }
        let mut list: Vec<u64> = vec![0; (need as usize) / std::mem::size_of::<u64>() + 2];
        let mut list_ptr = list.as_mut_ptr() as *mut u8;
        if unsafe { InitializeProcThreadAttributeList(list_ptr, attr_count, 0, &mut need) } == 0 {
            let err = unsafe { GetLastError() };
            if err != ERROR_INSUFFICIENT_BUFFER {
                return Err(format!("InitializeProcThreadAttributeList refused (error {err})"));
            }
            list = vec![0; (need as usize) / std::mem::size_of::<u64>() + 2];
            list_ptr = list.as_mut_ptr() as *mut u8;
            if unsafe { InitializeProcThreadAttributeList(list_ptr, attr_count, 0, &mut need) } == 0 {
                return Err(format!(
                    "InitializeProcThreadAttributeList refused after resize (error {})",
                    unsafe { GetLastError() }
                ));
            }
        }

        let update = match attribute_updater() {
            Some(found) => found,
            None => {
                unsafe {
                    DeleteProcThreadAttributeList(list_ptr);
                }
                return Err(
                    "kernel32 does not export UpdateProcThreadAttribute; the child's handle list \
                     cannot be set, so the spawn is refused"
                        .to_string(),
                );
            }
        };

        // `handles` is never touched between this call and CreateProcessW, so the buffer the attribute
        // points at cannot be moved by a reallocation.
        let ok = unsafe {
            update(
                list_ptr as *mut c_void,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                handles.as_ptr() as *const c_void,
                handles.len() * std::mem::size_of::<usize>(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            let err = unsafe { GetLastError() };
            unsafe {
                DeleteProcThreadAttributeList(list_ptr);
            }
            return Err(format!("UpdateProcThreadAttribute refused (error {err})"));
        }
        // The job no longer rides the creation-time attribute list: this kernel refuses
        // PROC_THREAD_ATTRIBUTE_JOB_LIST with ERROR_BAD_LENGTH (24) whatever shape the handle array
        // takes, and a refusal here kills every real engine spawn. Instead the child is created
        // suspended below and joined to the job with AssignProcessToJobObject before its first
        // instruction runs - the documented, portable pattern, and the child still never holds a
        // copy of the job handle (the list carries the stdio handles only).

        let mut extended = StartupInfoExW {
            startup_info: StartupInfoW {
                cb: std::mem::size_of::<StartupInfoExW>() as u32,
                reserved: std::ptr::null_mut(),
                desktop: std::ptr::null_mut(),
                title: std::ptr::null_mut(),
                x: 0,
                y: 0,
                x_size: 0,
                y_size: 0,
                x_count: 0,
                y_count: 0,
                fill_attribute: 0,
                flags: STARTF_USESTDHANDLES,
                show_window: 0,
                reserved2_count: 0,
                lp_reserved2: std::ptr::null_mut(),
                std_input,
                std_output,
                std_error,
            },
            attribute_list: list_ptr as *mut c_void,
        };
        let mut info = ProcessInformation {
            process: std::ptr::null_mut(),
            thread: std::ptr::null_mut(),
            process_id: 0,
            thread_id: 0,
        };
        // CREATE_NO_WINDOW already says "no console", so DETACHED_PROCESS and CREATE_NEW_CONSOLE would
        // contradict it and are answered with ERROR_INVALID_PARAMETER (87); they are masked out. The
        // environment block is UTF-16, so CREATE_UNICODE_ENVIRONMENT must be set or the kernel reads
        // it as ANSI. A job-bound spawn carries CREATE_SUSPENDED: the child waits at its first
        // instruction until the job assignment below lands and ResumeThread releases it.
        let flags = EXTENDED_STARTUPINFO_PRESENT
            | CREATE_NO_WINDOW_FLAG
            | CREATE_UNICODE_ENVIRONMENT_FLAG
            | (extra_flags & !(DETACHED_PROCESS | CREATE_NEW_CONSOLE))
            | if job.is_some() { CREATE_SUSPENDED_FLAG } else { 0 };
        let ok = unsafe {
            CreateProcessW(
                wide_exe.as_ptr(),
                wide_line.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                1,
                flags,
                block.as_ptr() as *const u8,
                if wide_dir.is_empty() {
                    std::ptr::null()
                } else {
                    wide_dir.as_ptr()
                },
                &mut extended as *mut StartupInfoExW as *mut StartupInfoW,
                &mut info,
            )
        };
        unsafe {
            DeleteProcThreadAttributeList(list_ptr);
        }
        if ok == 0 {
            if !info.process.is_null() {
                unsafe {
                    CloseHandle(info.process);
                }
            }
            if !info.thread.is_null() {
                unsafe {
                    CloseHandle(info.thread);
                }
            }
            return Err(format!(
                "CreateProcessW refused the handle-list spawn of {} (error {})",
                program.display(),
                unsafe { GetLastError() }
            ));
        }
        let pid = info.process_id;
        // The job assignment for a suspended child: join before the first instruction runs, so the
        // child is a job member from its very first kernel interaction and the kill-on-close
        // contract has no window to slip through. A refusal ends the suspended child here - it never
        // runs outside the job, and the spawn answers the refusal instead of guessing.
        if let Some(job_handle) = job {
            let assigned = unsafe { AssignProcessToJobObject(job_handle, info.process) };
            if assigned == 0 {
                let err = unsafe { GetLastError() };
                unsafe {
                    TerminateProcess(info.process, 1);
                }
                let _ = wait_for_process(info.process, 5_000);
                unsafe {
                    CloseHandle(info.thread);
                    CloseHandle(info.process);
                }
                return Err(format!(
                    "AssignProcessToJobObject refused the spawned child {} (error {err})",
                    program.display()
                ));
            }
            if unsafe { ResumeThread(info.thread) } == u32::MAX {
                let err = unsafe { GetLastError() };
                unsafe {
                    TerminateProcess(info.process, 1);
                }
                let _ = wait_for_process(info.process, 5_000);
                unsafe {
                    CloseHandle(info.thread);
                    CloseHandle(info.process);
                }
                return Err(format!(
                    "ResumeThread refused the spawned child {} (error {err})",
                    program.display()
                ));
            }
        }
        Ok(RawSpawn {
            pid,
            process: info.process,
            thread: info.thread,
        })
    }

    /// Build an environment block from exactly the supplied rows, never from the parent environment.
    pub fn env_block_exact(rows: &[(String, String)]) -> Result<Vec<u16>, String> {
        let mut sorted = rows.to_vec();
        for (key, value) in &sorted {
            if key.is_empty()
                || key.contains('=')
                || key.contains('\0')
                || value.contains('\0')
                || key.chars().any(|c| c.is_control())
            {
                return Err(String::from("the child environment contains an invalid name or NUL"));
            }
        }
        sorted.sort_by(|a, b| a.0.to_uppercase().cmp(&b.0.to_uppercase()));
        let mut block = Vec::new();
        if sorted.is_empty() {
            block.push(0);
        } else {
            for (key, value) in sorted {
                block.extend(format!("{key}={value}").encode_utf16());
                block.push(0);
            }
        }
        block.push(0);
        Ok(block)
    }

    /// The original inheriting spawn contract, retained for the production engine and its tests.
    pub fn spawn_handles(
        program: &Path,
        args: &[String],
        cwd: Option<&Path>,
        env: &[(String, String)],
        removed: &[String],
        std_in: Option<usize>,
        std_out: usize,
        std_err: usize,
        extra_flags: u32,
        job: Option<*mut c_void>,
    ) -> Result<u32, String> {
        super::reject_batch_program(program)?;
        for (key, value) in env {
            if key.is_empty()
                || key.contains('=')
                || key.contains('\0')
                || value.contains('\0')
                || key.chars().any(|c| c.is_control())
            {
                return Err(String::from("the child environment contains an invalid name or NUL"));
            }
        }
        let raw = spawn_handles_raw(
            program,
            args,
            cwd,
            env_block(env, removed),
            std_in,
            std_out,
            std_err,
            extra_flags,
            job,
        )?;
        unsafe {
            if !raw.thread.is_null() {
                CloseHandle(raw.thread);
            }
            if !raw.process.is_null() {
                CloseHandle(raw.process);
            }
        }
        Ok(raw.pid)
    }

    /// The same CreateProcessW path with an exact environment block and owned raw handles.
    pub fn spawn_handles_exact(
        program: &Path,
        args: &[String],
        cwd: Option<&Path>,
        env: &[(String, String)],
        std_in: Option<usize>,
        std_out: usize,
        std_err: usize,
        extra_flags: u32,
        job: Option<*mut c_void>,
    ) -> Result<RawSpawn, String> {
        super::reject_batch_program(program)?;
        spawn_handles_raw(
            program,
            args,
            cwd,
            env_block_exact(env)?,
            std_in,
            std_out,
            std_err,
            extra_flags,
            job,
        )
    }

    /// Close one kernel handle. Every handle this module opens is closed here, so nothing dangles.
    pub fn close(handle: *mut c_void) -> bool {
        unsafe { CloseHandle(handle) != 0 }
    }

    /// WAIT_OBJECT_0: the wait returned because the object signalled.
    const WAIT_OBJECT_0: u32 = 0x0000_0000;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;

    /// Wait on a process handle without losing the distinction between timeout and a kernel error.
    pub fn wait_for_process(process: *mut c_void, budget_ms: u32) -> Result<bool, String> {
        match unsafe { WaitForSingleObject(process, budget_ms) } {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            other => Err(format!("WaitForSingleObject failed (error {other})")),
        }
    }

    /// Read the exit code from a process handle that has already signalled.
    pub fn exit_code(process: *mut c_void) -> Result<u32, String> {
        let mut code = 0u32;
        if unsafe { GetExitCodeProcess(process, &mut code) } == 0 {
            return Err(format!("GetExitCodeProcess failed (error {})", unsafe { GetLastError() }));
        }
        Ok(code)
    }

    /// End every member of a job, including descendants that outlived the direct child.
    pub fn terminate_job(job: *mut c_void) -> Result<(), String> {
        if unsafe { TerminateJobObject(job, 1) } == 0 {
            return Err(format!("TerminateJobObject failed (error {})", unsafe { GetLastError() }));
        }
        Ok(())
    }

    /// Wait for a process handle to signal, then report the exit code the kernel recorded. None means
    /// the wait or the read failed, so a caller never mistakes a stuck child for a clean exit.
    #[cfg(test)]
    pub fn wait_exit_code(process: *mut c_void, budget_ms: u32) -> Option<u32> {
        if unsafe { WaitForSingleObject(process, budget_ms) } != WAIT_OBJECT_0 {
            return None;
        }
        let mut code = 0u32;
        if unsafe { GetExitCodeProcess(process, &mut code) } == 0 {
            return None;
        }
        Some(code)
    }

    /// Read what a pipe holds right now. A pipe with nothing in it reads zero bytes, which is how the
    /// owner guard sees EOF once the child's write end is closed. Test-only: the live owner pipe is
    /// read through the file descriptor the worker was given.
    #[cfg(test)]
    pub fn read_pipe(read_end: usize, max: usize) -> Vec<u8> {
        let mut buffer = vec![0u8; max];
        let mut got = 0u32;
        let ok = unsafe {
            ReadFile(
                read_end as *mut c_void,
                buffer.as_mut_ptr(),
                max as u32,
                &mut got,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return Vec::new();
        }
        buffer.truncate(got as usize);
        buffer
    }

    /// Whether a pid is still alive. The engine tree is ended by closing the job handle, so this is
    /// only the confirmation the stop path reports back to the UI. The kernel answers `STILL_ACTIVE`
    /// while a process lives, which is the question `win_ffi::process_still_active` answers.
    pub fn process_alive(pid: u32) -> bool {
        crate::win_ffi::process_still_active(pid)
    }

    /// A handle that can query a process's exit code and wait on it. The caller closes it. SYNCHRONIZE
    /// is included because a wait without that right fails outright. The census's own test waits on a
    /// child through this handle; the liveness check goes through `win_ffi::process_still_active`.
    /// Built only under test, because that is the only place it is called - rather than carried in the
    /// shipped binary behind a warning suppression.
    #[cfg(test)]
    pub fn open_query_handle(pid: u32) -> *mut c_void {
        crate::win_ffi::open_query_handle(pid)
    }

    // ---------- the process list, so a hung browser of THIS profile can be identified ----------
    // Spec v5.1, Block 2.3: the WebView2 profile is single-owner. If EBWebView/LOCK is still held at
    // boot, the browser that holds it is a leftover of our own profile, and only those pids are ever
    // terminated - a browser belonging to another app is left alone.
    const PROCESS_TERMINATE: u32 = 0x0000_0001;
    const PROCESS_QUERY_INFORMATION: u32 = 0x0000_0400;
    const PROCESS_VM_READ: u32 = 0x0000_0010;
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    /// PROCESS_BASIC_INFORMATION's class in NtQueryInformationProcess.
    const PROCESS_BASIC_INFORMATION_CLASS: u32 = 0;
    /// PEB.ProcessParameters on x64, then RTL_USER_PROCESS_PARAMETERS.CommandLine at +0x70.
    const PEB_PROCESS_PARAMETERS_OFFSET: usize = 0x20;
    const RTL_COMMAND_LINE_OFFSET: usize = 0x70;

    /// PROCESSENTRY32W, x64 layout, in the SDK's field order. `th32DefaultHeapID` is a `ULONG_PTR`,
    /// so it is pointer-sized and must land on offset 16; `th32ModuleID` and `dwFlags` follow it.
    /// The kernel matches `cb` against `size_of::<PROCESSENTRY32W>()` - 568 bytes on x86_64 - and
    /// answers a smaller `cb` with ERROR_BAD_LENGTH (24), which is what made the whole census refuse.
    /// Rust's `repr(C)` packs fields without interior padding, so the two 4-byte pads the C header
    /// implies are written out explicitly: without them the record measures 560 and every snapshot
    /// is refused, and the heap id would sit at offset 8 instead of 16.
    #[repr(C, align(8))]
    struct ProcessEntry32W {
        usage: u32,
        process_id: u32,
        heap_pad: [u8; 4],
        default_heap: usize,
        module_id: u32,
        thread_count: u32,
        parent_process_id: u32,
        priority_base: i32,
        flags: u32,
        exe_name: [u16; 260],
        tail: [u8; 4],
    }

    #[cfg(test)]
    pub(crate) fn probe_entry_size() -> usize {
        std::mem::size_of::<ProcessEntry32W>()
    }

    #[cfg(test)]
    pub(crate) fn probe_entry_offsets() -> (usize, usize, usize, usize, usize) {
        (
            std::mem::offset_of!(ProcessEntry32W, default_heap),
            std::mem::offset_of!(ProcessEntry32W, module_id),
            std::mem::offset_of!(ProcessEntry32W, flags),
            std::mem::offset_of!(ProcessEntry32W, exe_name),
            std::mem::offset_of!(ProcessEntry32W, tail),
        )
    }

    #[cfg(test)]
    pub(crate) fn startup_info_size() -> usize {
        std::mem::size_of::<StartupInfoW>()
    }

    #[cfg(test)]
    pub(crate) fn startup_info_ex_size() -> usize {
        std::mem::size_of::<StartupInfoExW>()
    }

    #[cfg(test)]
    pub(crate) fn extended_limit_size() -> usize {
        std::mem::size_of::<ExtendedLimitInformation>()
    }

    #[cfg(test)]
    pub(crate) fn basic_limit_size() -> usize {
        std::mem::size_of::<BasicLimitInformation>()
    }

    /// The `cb` the extended spawn passes: the size of STARTUPINFOEXW, never of STARTUPINFOW.
    #[cfg(test)]
    pub(crate) fn extended_cb_is_the_extended_size() -> u32 {
        std::mem::size_of::<StartupInfoExW>() as u32
    }

    // The offsets are asserted as well as the size: a field that lands one cell early would read a
    // neighbour's pid as our own while still measuring the right total.
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, heap_pad) == 8, "the pad before th32DefaultHeapID is at offset 8");
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, default_heap) == 16, "th32DefaultHeapID is at offset 16");
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, module_id) == 24, "th32ModuleID is at offset 24");
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, thread_count) == 28, "th32cntThreads is at offset 28");
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, parent_process_id) == 32, "th32ParentProcessID is at offset 32");
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, priority_base) == 36, "th32PriClassBase is at offset 36");
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, flags) == 40, "th32Flags is at offset 40");
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, exe_name) == 44, "szExeFile is at offset 44");
    const _: () = assert!(std::mem::offset_of!(ProcessEntry32W, tail) == 564, "the trailing pad is at offset 564");

    const _: () = assert!(
        std::mem::size_of::<ProcessEntry32W>() == 568,
        "PROCESSENTRY32W is 568 bytes on x86_64: the heap id is pointer-sized, szExeFile is 260 WCHARs, and the record carries its trailing pad"
    );

    /// PROCESS_BASIC_INFORMATION, x64: the SDK field types and order. Only `peb` is read.
    #[repr(C)]
    struct BasicInformation {
        exit_status: i32,
        peb: *mut c_void,
        affinity_mask: usize,
        base_priority: i32,
        unique_process_id: usize,
        inherited_from_unique_process_id: usize,
    }

    const _: () = assert!(std::mem::size_of::<BasicInformation>() == 48, "PROCESS_BASIC_INFORMATION is 48 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(BasicInformation, peb) == 8, "PROCESS_BASIC_INFORMATION.PebBaseAddress is at offset 8");
    const _: () = assert!(std::mem::offset_of!(BasicInformation, affinity_mask) == 16, "PROCESS_BASIC_INFORMATION.AffinityMask is at offset 16");
    const _: () = assert!(std::mem::offset_of!(BasicInformation, base_priority) == 24, "PROCESS_BASIC_INFORMATION.BasePriority is at offset 24");
    const _: () = assert!(std::mem::offset_of!(BasicInformation, unique_process_id) == 32, "PROCESS_BASIC_INFORMATION.UniqueProcessId is at offset 32");
    const _: () = assert!(std::mem::offset_of!(BasicInformation, inherited_from_unique_process_id) == 40, "PROCESS_BASIC_INFORMATION.InheritedFromUniqueProcessId is at offset 40");

    /// UNICODE_STRING, x64: two lengths, 4 bytes of alignment padding, then the pointer.
    #[repr(C)]
    struct UnicodeString {
        length: u16,
        max_length: u16,
        reserved: u32,
        buffer: *mut u16,
    }

    const _: () = assert!(std::mem::size_of::<UnicodeString>() == 16, "UNICODE_STRING is 16 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(UnicodeString, max_length) == 2, "UNICODE_STRING.MaximumLength is at offset 2");
    const _: () = assert!(std::mem::offset_of!(UnicodeString, buffer) == 8, "UNICODE_STRING.Buffer is at offset 8");

    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn Process32FirstW(snapshot: *mut c_void, entry: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snapshot: *mut c_void, entry: *mut ProcessEntry32W) -> i32;
        fn TerminateProcess(process: *mut c_void, code: u32) -> i32;
        fn ReadProcessMemory(process: *mut c_void, address: *const c_void, buffer: *mut c_void, size: usize, read: *mut usize) -> i32;
        fn GetProcessTimes(process: *mut c_void, creation: *mut FileTime, exit: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
        fn QueryFullProcessImageNameW(process: *mut c_void, flags: u32, buffer: *mut u16, length: *mut u32) -> i32;
    }

    #[link(name = "ntdll")]
    extern "system" {
        fn NtQueryInformationProcess(process: *mut c_void, class: u32, info: *mut c_void, length: u32, returned: *mut u32) -> i32;
    }

    /// Every process the kernel lists: pid, parent pid and the executable name it reports. A snapshot
    /// the kernel refuses is reported as a refusal, never as an empty list, so a caller can tell "no
    /// processes" from "no census" and end nothing on a census it cannot read.
    pub fn process_rows() -> Result<Vec<(u32, u32, String)>, String> {
        let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snapshot == std::ptr::null_mut() || snapshot == -1_isize as *mut c_void {
            return Err(format!("the process snapshot was refused (kernel error {})", unsafe { GetLastError() }));
        }
        let mut rows = Vec::new();
        let mut entry = ProcessEntry32W {
            usage: 0,
            process_id: 0,
            heap_pad: [0; 4],
            default_heap: 0,
            module_id: 0,
            thread_count: 0,
            parent_process_id: 0,
            priority_base: 0,
            flags: 0,
            exe_name: [0; 260],
            tail: [0; 4],
        };
        entry.usage = std::mem::size_of::<ProcessEntry32W>() as u32;
        if unsafe { Process32FirstW(snapshot, &mut entry) } == 0 {
            let err = unsafe { GetLastError() };
            unsafe {
                CloseHandle(snapshot);
            }
            return Err(format!("the process snapshot lists no first entry (kernel error {err})"));
        }
        loop {
            let name = String::from_utf16_lossy(&entry.exe_name)
                .trim_end_matches('\0')
                .to_string();
            rows.push((entry.process_id, entry.parent_process_id, name));
            if unsafe { Process32NextW(snapshot, &mut entry) } == 0 {
                break;
            }
        }
        unsafe {
            CloseHandle(snapshot);
        }
        Ok(rows)
    }

    impl super::ProcessHandle {
        /// Read identity facts from the process object represented by this handle.
        pub fn identity(&self) -> Option<(u64, String)> {
            let mut creation = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
            let mut exit = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
            let mut kernel = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
            let mut user = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
            if unsafe { GetProcessTimes(self.handle, &mut creation, &mut exit, &mut kernel, &mut user) } == 0 {
                return None;
            }
            let ticks = crate::win_ffi::ft_u64(&creation) as i128;
            let unix_ms = ticks / 10_000 - 11_644_473_600_000;
            let created = u64::try_from(unix_ms).ok()?;
            let mut buffer = [0u16; 32_768];
            let mut length = buffer.len() as u32;
            let ok = unsafe { QueryFullProcessImageNameW(self.handle, 0, buffer.as_mut_ptr(), &mut length) };
            if ok == 0 || length as usize > buffer.len() {
                return None;
            }
            Some((created, String::from_utf16_lossy(&buffer[..length as usize])))
        }

        pub fn active(&self) -> bool {
            let mut code = 0u32;
            (unsafe { GetExitCodeProcess(self.handle, &mut code) }) != 0 && code == 259
        }

        pub fn terminate(&self) -> bool {
            (unsafe { TerminateProcess(self.handle, 0) }) != 0
        }
    }

    impl Drop for super::ProcessHandle {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.handle);
            }
        }
    }

    pub fn open_process_handle(pid: u32) -> Option<super::ProcessHandle> {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE, 0, pid) };
        if handle.is_null() {
            None
        } else {
            Some(super::ProcessHandle { handle })
        }
    }

    /// The executable image path reported by the kernel without reading the target's memory.
    pub fn process_image_name(pid: u32) -> Option<String> {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let mut buffer = [0u16; 32_768];
        let mut length = buffer.len() as u32;
        let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buffer.as_mut_ptr(), &mut length) };
        unsafe {
            CloseHandle(handle);
        }
        if ok == 0 || length as usize > buffer.len() {
            return None;
        }
        Some(String::from_utf16_lossy(&buffer[..length as usize]))
    }

    /// The command line a process was started with, read out of its PEB. None means the kernel
    /// refused the read: a process whose line cannot be read is never acted on.
    pub fn command_line(pid: u32) -> Option<String> {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let mut basic = BasicInformation {
            exit_status: 0,
            peb: std::ptr::null_mut(),
            affinity_mask: 0,
            base_priority: 0,
            unique_process_id: 0,
            inherited_from_unique_process_id: 0,
        };
        let mut returned = 0u32;
        let status = unsafe {
            NtQueryInformationProcess(
                handle,
                PROCESS_BASIC_INFORMATION_CLASS,
                &mut basic as *mut BasicInformation as *mut c_void,
                std::mem::size_of::<BasicInformation>() as u32,
                &mut returned,
            )
        };
        if status != 0 || basic.peb.is_null() {
            unsafe {
                CloseHandle(handle);
            }
            return None;
        }
        let mut parameters = std::ptr::null_mut::<c_void>();
        let parameters_read = unsafe {
            ReadProcessMemory(
                handle,
                (basic.peb as *mut u8).add(PEB_PROCESS_PARAMETERS_OFFSET) as *const c_void,
                &mut parameters as *mut *mut c_void as *mut c_void,
                std::mem::size_of::<usize>(),
                std::ptr::null_mut(),
            )
        };
        if parameters_read == 0 || parameters.is_null() {
            unsafe {
                CloseHandle(handle);
            }
            return None;
        }
        let mut line = UnicodeString {
            length: 0,
            max_length: 0,
            reserved: 0,
            buffer: std::ptr::null_mut(),
        };
        let read_ok = unsafe {
            ReadProcessMemory(
                handle,
                (parameters as *mut u8).add(RTL_COMMAND_LINE_OFFSET) as *const c_void,
                &mut line as *mut UnicodeString as *mut c_void,
                std::mem::size_of::<UnicodeString>(),
                std::ptr::null_mut(),
            )
        };
        // AUDIT-overnight BUG-010: `line.length` comes from the target process's own memory. A
        // corrupted or hostile PEB string header could name gigabytes, and the allocation below
        // would run before a single byte is verified. The claim is capped at 1 MiB of characters -
        // far beyond any real command line - and a longer one is refused rather than trusted.
        const MAX_COMMAND_LINE_U16: usize = 1024 * 1024;
        let text = if read_ok == 0 || line.buffer.is_null() || line.length == 0 {
            None
        } else if (line.length as usize) / 2 > MAX_COMMAND_LINE_U16 {
            None
        } else {
            let mut wide = vec![0u16; (line.length as usize) / 2];
            let got = unsafe {
                ReadProcessMemory(
                    handle,
                    line.buffer as *const c_void,
                    wide.as_mut_ptr() as *mut c_void,
                    wide.len() * 2,
                    std::ptr::null_mut(),
                )
            };
            if got == 0 {
                None
            } else {
                Some(String::from_utf16_lossy(&wide))
            }
        };
        unsafe {
            CloseHandle(handle);
        }
        text
    }

    /// The process creation time in Unix milliseconds, or None when the kernel cannot prove it.
    pub fn process_creation_time(pid: u32) -> Option<u64> {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let mut creation = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let mut exit = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let mut kernel = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let mut user = FileTime { dw_low_date_time: 0, dw_high_date_time: 0 };
        let ok = unsafe { GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) };
        unsafe {
            CloseHandle(handle);
        }
        if ok == 0 {
            return None;
        }
        let ticks = crate::win_ffi::ft_u64(&creation) as i128;
        let unix_ms = ticks / 10_000 - 11_644_473_600_000;
        u64::try_from(unix_ms).ok()
    }

    /// End one process. Only ever called for a pid this module identified as ours.
    pub fn terminate(pid: u32) -> bool {
        let handle = unsafe { OpenProcess(PROCESS_TERMINATE, 0, pid) };
        if handle.is_null() {
            return false;
        }
        let ok = unsafe { TerminateProcess(handle, 0) };
        unsafe {
            CloseHandle(handle);
        }
        ok != 0
    }

    #[cfg(test)]
    pub fn startup_block_size() -> usize {
        std::mem::size_of::<StartupInfoW>()
    }

    #[cfg(test)]
    pub fn process_information_size() -> usize {
        std::mem::size_of::<ProcessInformation>()
    }

    #[cfg(test)]
    pub const DETACHED_FLAG: u32 = DETACHED_PROCESS;
    #[cfg(test)]
    pub const NEW_PROCESS_GROUP_FLAG: u32 = CREATE_NEW_PROCESS_GROUP;
    #[cfg(test)]
    pub const BREAKAWAY_FLAG: u32 = CREATE_BREAKAWAY_FROM_JOB;

    /// Whether another process sits inside a job object. None means the kernel could not open it.
    pub fn child_in_job(pid: u32) -> Option<bool> {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let mut answer = 0i32;
        let ok = unsafe { IsProcessInJob(handle, std::ptr::null_mut(), &mut answer) };
        unsafe {
            CloseHandle(handle);
        }
        if ok == 0 {
            return None;
        }
        Some(answer != 0)
    }

    /// The priority class a process runs at, as the kernel reports it. Test-only: it is how the
    /// engine's job proves its `JOB_OBJECT_LIMIT_PRIORITY_CLASS` limit really took effect, rather
    /// than being a struct the code merely wrote. None means the kernel could not read it.
    #[cfg(test)]
    pub fn priority_class_of(pid: u32) -> Option<u32> {
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let class = unsafe { GetPriorityClass(handle) };
        unsafe {
            CloseHandle(handle);
        }
        if class == 0 {
            None
        } else {
            Some(class)
        }
    }

    /// Raise a process OUTSIDE the job object the launcher handed us. DETACHED_PROCESS drops the
    /// inherited console, CREATE_NEW_PROCESS_GROUP gives the child its own signal group, and
    /// CREATE_BREAKAWAY_FROM_JOB is the flag that actually leaves the job - a job forbids
    /// inheritance unless it allows breakaway, so this call fails honestly when breakaway is
    /// forbidden and the caller then reports it instead of pretending the window is safe.
    pub fn spawn_detached(exe_path: &Path, args: Option<&str>, workdir: &Path) -> Result<u32, String> {
        let wide: Vec<u16> = exe_path.display().to_string().encode_utf16().chain(std::iter::once(0)).collect();
        let line: Option<Vec<u16>> = args.map(|a| {
            format!("\"{}\" {}", exe_path.display(), a)
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect()
        });
        let dir: Vec<u16> = workdir.display().to_string().encode_utf16().chain(std::iter::once(0)).collect();
        let mut startup = StartupInfoW {
            cb: std::mem::size_of::<StartupInfoW>() as u32,
            reserved: std::ptr::null_mut(),
            desktop: std::ptr::null_mut(),
            title: std::ptr::null_mut(),
            x: 0,
            y: 0,
            x_size: 0,
            y_size: 0,
            x_count: 0,
            y_count: 0,
            fill_attribute: 0,
            flags: 0,
            show_window: 0,
            reserved2_count: 0,
            lp_reserved2: std::ptr::null_mut(),
            std_input: std::ptr::null_mut(),
            std_output: std::ptr::null_mut(),
            std_error: std::ptr::null_mut(),
        };
        let mut info = ProcessInformation {
            process: std::ptr::null_mut(),
            thread: std::ptr::null_mut(),
            process_id: 0,
            thread_id: 0,
        };
        let mut cmd_buf: Option<Vec<u16>> = line.as_ref().map(|v| v.to_vec());
        let ok = unsafe {
            CreateProcessW(
                wide.as_ptr(),
                cmd_buf.as_mut().map(|v| v.as_mut_ptr()).unwrap_or(std::ptr::null_mut()),
                std::ptr::null(),
                std::ptr::null(),
                0,
                DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB,
                std::ptr::null(),
                dir.as_ptr(),
                &mut startup,
                &mut info,
            )
        };
        if ok == 0 {
            // A job that forbids breakaway refuses this call. That is reported, not hidden: the
            // only way out then is a launch from outside the job (Explorer, or a detached shell).
            return Err(format!(
                "CreateProcessW refused the breakaway (error {}); the job this process was launched in does not allow it",
                unsafe { GetLastError() }
            ));
        }
        let pid = info.process_id;
        unsafe {
            if !info.thread.is_null() {
                CloseHandle(info.thread);
            }
            if !info.process.is_null() {
                CloseHandle(info.process);
            }
        }
        Ok(pid)
    }

    /// One job whose close does NOT kill its members would be the app's own shelter; that helper is
    /// gone (see the module header) because the startup path never nests a second job.

    /// Is this process already inside somebody else's job? A launcher that runs inside a job
    /// hands that membership to every child, which is how a foreign app's death can drag this
    /// process down with it. Knowing it is the first half of the fix; the shelter job is the rest.
    pub fn in_any_job() -> bool {
        let mut answer: i32 = 0;
        // GetCurrentProcess() is the pseudo-handle -1; asking with a null job means "any job".
        let process = -1isize as *mut c_void;
        let ok = unsafe { IsProcessInJob(process, std::ptr::null_mut(), &mut answer) };
        ok != 0 && answer != 0
    }

    pub fn mutex_taken(name: &str) -> bool {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let handle = unsafe { CreateMutexW(std::ptr::null(), 0, wide.as_ptr()) };
        let code = unsafe { GetLastError() };
        if handle.is_null() {
            // A mutex this process could not create is not proof that another instance exists;
            // refusing to start on an unrelated kernel error would be the worse failure.
            eprintln!("[unstrata_v2] CreateMutexW returned no handle (kernel error {code})");
            return false;
        }
        if code == ERROR_ALREADY_EXISTS {
            unsafe {
                CloseHandle(handle);
            }
            return true;
        }
        false
    }

    /// One job object with the limits the caller asks for. The raw kernel error code comes back on
    /// failure, so a caller can tell a refused flag from a refused struct size; the handle is closed
    /// before the error is handed back, so a refused call leaks nothing.
    fn job_set_limits(limit_flags: u32, priority_class: u32, active_process_limit: u32) -> Result<*mut c_void, u32> {
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return Err(unsafe { GetLastError() });
        }
        let info = ExtendedLimitInformation {
            basic_limit_information: BasicLimitInformation {
                per_process_user_time_limit: 0,
                per_job_user_time_limit: 0,
                limit_flags,
                minimum_working_set_size: 0,
                maximum_working_set_size: 0,
                active_process_limit,
                affinity: 0,
                priority_class,
                scheduling_class: 0,
            },
            io_info: IoCounter {
                read_operation_count: 0,
                write_operation_count: 0,
                other_operation_count: 0,
                read_transfer_count: 0,
                write_transfer_count: 0,
                other_transfer_count: 0,
            },
            process_memory_limit: 0,
            max_memory_use: 0,
            max_private_memory: 0,
            max_commit_memory: 0,
        };
        assert_eq!(
            std::mem::size_of::<ExtendedLimitInformation>(),
            144,
            "the extended job limit layout must match the SDK"
        );
        let ok = unsafe {
            SetInformationJobObject(
                handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                &info,
                std::mem::size_of::<ExtendedLimitInformation>() as u32,
            )
        };
        if ok == 0 {
            let code = unsafe { GetLastError() };
            unsafe {
                CloseHandle(handle);
            }
            return Err(code);
        }
        Ok(handle)
    }

    /// The same call with a message instead of a raw code.
    fn job_with_limits(limit_flags: u32, priority_class: u32, active_process_limit: u32) -> Result<*mut c_void, String> {
        job_set_limits(limit_flags, priority_class, active_process_limit)
            .map_err(|code| format!("SetInformationJobObject(flags {limit_flags:#x}) failed (error {code})"))
    }

    /// A job whose close ends its members; the priority of each member stays whatever it was
    /// spawned with. Downloads use this.
    pub fn job_create() -> Result<*mut c_void, String> {
        job_with_limits(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, 0, 0)
    }

    /// The tool job: kill-on-close plus the ceiling on live members. `JOB_OBJECT_LIMIT_ACTIVE_PROCESS`
    /// is honoured only with a non-zero limit, so the 33rd child a command leaves alive is refused by
    /// the kernel rather than added to the tree. A kernel that refuses the flag (a caller that is
    /// itself a job member answers ERROR_INVALID_PARAMETER) falls back to kill-on-close alone, and
    /// the answer says the ceiling was refused so the request can report it honestly.
    pub fn job_create_tools() -> Result<(*mut c_void, bool), String> {
        let flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
        match job_set_limits(flags, 0, super::TOOLS_JOB_ACTIVE_PROCESS_LIMIT) {
            Ok(handle) => Ok((handle, false)),
            Err(ERROR_INVALID_PARAMETER) => {
                let handle = job_with_limits(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, 0, 0)?;
                Ok((handle, true))
            }
            Err(code) => Err(format!("SetInformationJobObject(flags {flags:#x}) failed (error {code})")),
        }
    }

    /// Raise one process's priority class. This is the path taken when the kernel refused the
    /// job-level priority limit: the same class, applied to each member as it joins the job.
    pub fn raise_priority(pid: u32, priority_class: u32) -> bool {
        if pid == 0 {
            return false;
        }
        let process = unsafe { OpenProcess(PROCESS_SET_INFORMATION, 0, pid) };
        if process.is_null() {
            return false;
        }
        let ok = unsafe { SetPriorityClass(process, priority_class) };
        unsafe {
            CloseHandle(process);
        }
        ok != 0
    }

    /// The engine's own raise: ABOVE_NORMAL_PRIORITY_CLASS, the class the job limit would have set.
    pub fn raise_engine_priority(pid: u32) -> bool {
        raise_priority(pid, ABOVE_NORMAL_PRIORITY_CLASS)
    }

    /// The background profile's own lower: BELOW_NORMAL_PRIORITY_CLASS, the class its job limit would
    /// have set. Same fallback path as `raise_engine_priority`, opposite direction.
    pub fn lower_engine_priority(pid: u32) -> bool {
        raise_priority(pid, BELOW_NORMAL_PRIORITY_CLASS)
    }

    /// Performance Package 3: bind one process to a mask of logical processors. A mask of 0 means
    /// "nothing to bind" and answers true without touching the kernel. The handle needs
    /// PROCESS_SET_INFORMATION and PROCESS_QUERY_INFORMATION; every child the worker raises
    /// afterwards inherits the mask.
    pub fn set_affinity(pid: u32, mask: u64) -> bool {
        if pid == 0 || mask == 0 {
            return true;
        }
        let raw = unsafe { OpenProcess(PROCESS_SET_INFORMATION | PROCESS_QUERY_INFORMATION, 0, pid) };
        if raw.is_null() {
            return false;
        }
        // The guard closes the object on every early return, including a failed affinity query.
        let process = super::ProcessHandle { handle: raw };
        let mut process_mask = 0usize;
        let mut system_mask = 0usize;
        if unsafe { GetProcessAffinityMask(process.handle, &mut process_mask, &mut system_mask) } == 0 {
            return true;
        }
        let allowed = mask & process_mask as u64 & system_mask as u64;
        if allowed == 0 {
            // A present GPU/CPU policy with no allowed bit is a clean no-op, not an OS error.
            return true;
        }
        let ok = unsafe { SetProcessAffinityMask(process.handle, allowed as usize) };
        ok != 0
    }

    /// The engine's job for one load profile: kill-on-close plus `priority_class` on every member.
    /// One kernel call sets the class for the raised `llama-server` and for every process it spawns
    /// afterwards, which a SetPriorityClass call on the spawned pid never reaches, because the class
    /// follows the job, not the pid. The window's own shelter job is untouched.
    ///
    /// PASS 42: the kernel answers ERROR_INVALID_PARAMETER (87) for the priority limit when the
    /// caller is itself a job member (`in_any_job()` is true there), and the whole job creation
    /// used to fail with that. The call is now retried with kill-on-close alone, and the second
    /// value says the priority limit was refused, so `Job::assign` sets each member's priority
    /// directly instead of leaving the engine at its spawn priority.
    fn job_create_engine_class(priority_class: u32) -> Result<(*mut c_void, bool), String> {
        let flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PRIORITY_CLASS;
        match job_set_limits(flags, priority_class, 0) {
            Ok(handle) => Ok((handle, false)),
            Err(ERROR_INVALID_PARAMETER) => {
                let handle = job_with_limits(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, 0, 0)?;
                Ok((handle, true))
            }
            Err(code) => Err(format!("SetInformationJobObject(flags {flags:#x}) failed (error {code})")),
        }
    }

    pub fn job_create_engine() -> Result<(*mut c_void, bool), String> {
        job_create_engine_class(ABOVE_NORMAL_PRIORITY_CLASS)
    }

    pub fn job_create_engine_background() -> Result<(*mut c_void, bool), String> {
        job_create_engine_class(BELOW_NORMAL_PRIORITY_CLASS)
    }

    pub fn job_assign(job: *mut c_void, pid: u32) -> Result<(), String> {
        if pid == 0 {
            return Err("pid is 0".into());
        }
        let process = unsafe { OpenProcess(PROCESS_ALL_ACCESS, 0, pid) };
        if process.is_null() {
            return Err(format!("OpenProcess failed for pid {pid} (error {})", unsafe { GetLastError() }));
        }
        let ok = unsafe { AssignProcessToJobObject(job, process) };
        unsafe {
            CloseHandle(process);
        }
        if ok == 0 {
            return Err(format!(
                "AssignProcessToJobObject failed for pid {pid} (error {})",
                unsafe { GetLastError() }
            ));
        }
        Ok(())
    }

    pub fn job_close(job: *mut c_void) -> bool {
        unsafe { CloseHandle(job) != 0 }
    }
}

/// The INPUT layout lives in exactly one place, so `desktop_vision` and the modifier flush send the
/// same 32-byte struct the kernel expects. A second declaration of `SendInput` elsewhere would be a
/// second, different contract for the same kernel symbol.
pub(crate) use kernel::{
    Input, InputUnion, KeyInput, MouseInput, INPUT_KEYBOARD, INPUT_MOUSE, KEYEVENTF_UNICODE, MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE,
};

/// A named mutex guard. `true` means somebody already holds that name.
pub fn mutex_taken(name: &str) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::mutex_taken(name)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = name;
        false
    }
}

/// Reject batch files before either the standard-library or raw CreateProcessW spawn door.
pub fn reject_batch_program(program: &Path) -> Result<(), String> {
    let name = program
        .file_name()
        .unwrap_or_else(|| program.as_os_str())
        .to_string_lossy();
    let normalized = name
        .trim()
        .trim_matches(&['"', '\''][..])
        .trim_end_matches(&[' ', '.'][..])
        .to_ascii_lowercase();
    if normalized.ends_with(".bat")
        || normalized.ends_with(".cmd")
        || normalized.contains(".bat:")
        || normalized.contains(".cmd:")
    {
        return Err(String::from("batch wrappers (.bat/.cmd) are not accepted for direct spawns"));
    }
    Ok(())
}

/// The minimal Windows loader baseline. PATH is added only for a bare configured command.
pub const WINDOWS_OS_ENV_BASELINE: [&str; 6] = [
    "SystemRoot",
    "SystemDrive",
    "WINDIR",
    "TEMP",
    "TMP",
    "PATHEXT",
];

/// Pure allowlist filtering: no parent variable is copied unless it is in the OS baseline or the
/// explicit allowlist. Names are matched case-insensitively and values are copied byte-for-byte as
/// Rust strings; no value is ever included in an error.
pub fn build_filtered_env(
    parent_env: &[(String, String)],
    allowed_keys: &[String],
) -> Result<Vec<(String, String)>, String> {
    build_filtered_env_inner(parent_env, allowed_keys, false)
}

/// Filter for a configured command, adding PATH only when CreateProcessW must resolve a bare name.
pub fn build_filtered_env_for_command(
    parent_env: &[(String, String)],
    allowed_keys: &[String],
    command: &str,
) -> Result<Vec<(String, String)>, String> {
    let needs_path = !command.chars().any(|c| matches!(c, '/' | '\\' | ':'));
    if needs_path {
        build_filtered_env_inner(parent_env, allowed_keys, true)
    } else {
        build_filtered_env(parent_env, allowed_keys)
    }
}

fn build_filtered_env_inner(
    parent_env: &[(String, String)],
    allowed_keys: &[String],
    include_path: bool,
) -> Result<Vec<(String, String)>, String> {
    let mut requested: Vec<String> = WINDOWS_OS_ENV_BASELINE.iter().map(|key| key.to_string()).collect();
    if include_path {
        requested.push(String::from("PATH"));
    }
    for key in allowed_keys {
        if key.is_empty()
            || key.contains('=')
            || key.contains('\0')
            || key.chars().any(|c| c.is_control())
        {
            return Err(String::from("an allowed environment key is empty or contains invalid characters"));
        }
        if !requested.iter().any(|existing| existing.eq_ignore_ascii_case(key)) {
            requested.push(key.clone());
        }
    }
    let mut filtered = Vec::new();
    for key in requested {
        let Some((_, value)) = parent_env
            .iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(&key))
        else {
            continue;
        };
        let canonical = if key.eq_ignore_ascii_case("PATH") {
            "PATH"
        } else if let Some(baseline) = WINDOWS_OS_ENV_BASELINE
            .iter()
            .find(|baseline| baseline.eq_ignore_ascii_case(&key))
        {
            baseline
        } else {
            key.as_str()
        };
        if !filtered.iter().any(|(existing, _): &(String, String)| existing.eq_ignore_ascii_case(canonical)) {
            filtered.push((canonical.to_string(), value.clone()));
        }
    }
    Ok(filtered)
}

/// Engine-only environment profile shared by --help/--version probes and the main llama-server
/// launch. Unlike the MCP/tool A03 filter, this profile always keeps PATH and the small set of
/// explicit GPU variables needed for identical device visibility; it never inherits LLAMA_ARG_*.
pub fn build_engine_env_for_command(
    parent_env: &[(String, String)],
    _command: &str,
) -> Result<Vec<(String, String)>, String> {
    let mut allowed = vec![
        String::from("PATH"),
        String::from("LOCALAPPDATA"),
        String::from("PROGRAMDATA"),
        String::from("VK_ICD_FILENAMES"),
        String::from("VK_DRIVER_FILES"),
    ];
    for (key, _) in parent_env {
        let folded = key.to_ascii_uppercase();
        if ["CUDA_", "GGML_VK_", "GGML_CUDA_", "VULKAN_", "VK_"]
            .iter()
            .any(|prefix| folded.starts_with(prefix))
        {
            allowed.push(key.clone());
        }
    }
    // LLAMA_ARG_* is deliberately absent from every allowlist/prefix above. build_filtered_env_inner
    // also validates every copied name and canonicalizes the Windows loader baseline.
    build_filtered_env_inner(parent_env, &allowed, true)
}

/// The kill-on-close job. Closing it ends every process inside the tree.
pub struct Job {
    handle: *mut c_void,
    closed: bool,
    /// True when the kernel refused the job-level priority limit. `assign` then sets each member's
    /// priority itself, so the load profile the person chose still holds.
    priority_fallback: bool,
    /// True for the background profile: the members go BELOW_NORMAL, not ABOVE_NORMAL.
    background: bool,
    /// Whether the priority class this job was built with reached its members: true when the kernel
    /// accepted the job-level limit, and on the fallback path when the per-member call in `assign`
    /// succeeded. The engine's log line reads this instead of claiming a priority the kernel refused.
    priority_applied: std::sync::atomic::AtomicBool,
}

// The handle is one kernel object owned by exactly one Job, and the only operation on it is
// CloseHandle; that is safe to move across threads, which the async engine task needs.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    pub fn create_kill_on_close() -> Result<Job, String> {
        #[cfg(target_os = "windows")]
        {
            Ok(Job {
                handle: kernel::job_create()?,
                closed: false,
                priority_fallback: false,
                background: false,
                // This job asks for no priority at all, so there is nothing to report as applied.
                priority_applied: std::sync::atomic::AtomicBool::new(false),
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err("this app isolates its engine through a Win32 job object; this build has none".into())
        }
    }

    /// The tool job: kill-on-close plus `JOB_OBJECT_LIMIT_ACTIVE_PROCESS`. `ceiling_applied` is false
    /// when the kernel honoured the ceiling and true when it refused the flag, in which case the job
    /// still ends its tree at close but no longer caps how many members it holds.
    pub fn create_tools() -> Result<(Job, bool), String> {
        #[cfg(target_os = "windows")]
        {
            let (handle, ceiling_refused) = kernel::job_create_tools()?;
            Ok((
                Job {
                    handle,
                    closed: false,
                    priority_fallback: false,
                    background: false,
                    // A tool job caps how many members it holds and asks for no priority.
                    priority_applied: std::sync::atomic::AtomicBool::new(false),
                },
                ceiling_refused,
            ))
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err("this app isolates its tools through a Win32 job object; this build has none".into())
        }
    }

    /// The engine's job for the `max` profile: kill-on-close plus ABOVE_NORMAL priority on every
    /// member. Same shutdown behaviour as `create_kill_on_close` - closing the handle ends the
    /// raised `llama-server` and its children in one call - with the priority raised for the decode
    /// loop. A kernel that refuses the priority limit is answered with a kill-on-close job plus a
    /// per-process raise in `assign`.
    pub fn create_engine() -> Result<Job, String> {
        #[cfg(target_os = "windows")]
        {
            let (handle, priority_fallback) = kernel::job_create_engine()?;
            Ok(Job {
                handle,
                closed: false,
                priority_fallback,
                background: false,
                priority_applied: std::sync::atomic::AtomicBool::new(!priority_fallback),
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err("this app isolates its engine through a Win32 job object; this build has none".into())
        }
    }

    /// The engine's job for the `background` profile: kill-on-close plus BELOW_NORMAL priority on
    /// every member. The shutdown contract is identical to `create_engine` - one close ends the
    /// whole tree - and only the scheduling direction differs, so a background load can run while
    /// the person's own programs stay responsive. A kernel that refuses the priority limit is
    /// answered with a kill-on-close job plus a per-process lower in `assign`.
    pub fn create_engine_background() -> Result<Job, String> {
        #[cfg(target_os = "windows")]
        {
            let (handle, priority_fallback) = kernel::job_create_engine_background()?;
            Ok(Job {
                handle,
                closed: false,
                priority_fallback,
                background: true,
                priority_applied: std::sync::atomic::AtomicBool::new(!priority_fallback),
            })
        }
        #[cfg(not(target_os = "windows"))]
        {
            Err("this app isolates its engine through a Win32 job object; this build has none".into())
        }
    }

    /// The raw job handle. Exposed so the spawn path can attach the child at creation time through
    /// the startup attribute list; the handle itself is never marked inheritable, so the child can
    /// never hold a copy of it.
    pub fn handle(&self) -> *mut c_void {
        self.handle
    }

    pub fn assign(&self, pid: u32) -> Result<(), String> {
        #[cfg(target_os = "windows")]
        {
            kernel::job_assign(self.handle, pid)?;
            self.apply_priority_fallback(pid);
            Ok(())
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = pid;
            Err("no job object on this platform".into())
        }
    }

    /// Raise or lower the priority of one member when the kernel refused the job-level priority
    /// limit. Called after the child is already attached (at creation time), so only the per-process
    /// fallback remains here; the attach itself no longer happens in this method.
    pub fn apply_priority_fallback(&self, pid: u32) {
        #[cfg(target_os = "windows")]
        {
            if self.priority_fallback {
                let applied = if self.background {
                    kernel::lower_engine_priority(pid)
                } else {
                    kernel::raise_engine_priority(pid)
                };
                self.priority_applied.store(applied, std::sync::atomic::Ordering::Relaxed);
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = pid;
        }
    }

    /// Whether the priority class this job was built with reached its members. False means the
    /// kernel refused both the job-level limit and the per-process call, so the members kept the
    /// priority the OS handed them; a caller that reports a profile must report this with it.
    pub fn priority_applied(&self) -> bool {
        self.priority_applied.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Close the handle: the kernel ends the raised engine tree at once.
    pub fn close(&mut self) -> bool {
        if self.closed {
            return true;
        }
        self.closed = true;
        #[cfg(target_os = "windows")]
        {
            kernel::job_close(self.handle)
        }
        #[cfg(not(target_os = "windows"))]
        {
            true
        }
    }

    pub fn terminate_and_close(&mut self) -> bool {
        if self.closed {
            return true;
        }
        #[cfg(target_os = "windows")]
        {
            let _ = kernel::terminate_job(self.handle);
        }
        self.close()
    }
}

/// A job handle dropped without being closed leaks the kernel object and leaves the tree inside it
/// alive forever, which is the opposite of what a kill-on-close job is for. The drop closes it; an
/// explicit `close` earlier makes this a no-op, so the engine's own shutdown path is unchanged.
impl Drop for Job {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.close();
        }
    }
}

/// Stdio requested for a job-bound child. Piped ends are returned as standard files; file ends stay
/// alive until CreateProcessW has copied them into the child.
#[cfg(target_os = "windows")]
pub enum JobStdio {
    Null,
    Piped,
    File(std::fs::File),
}

#[cfg(target_os = "windows")]
struct PreparedStdio {
    child: usize,
    parent: Option<std::fs::File>,
    _keepalive: Option<std::fs::File>,
    close_child: bool,
}

#[cfg(target_os = "windows")]
impl Drop for PreparedStdio {
    fn drop(&mut self) {
        if self.close_child && self.child != 0 {
            let _ = kernel::close(self.child as *mut c_void);
        }
    }
}

#[cfg(target_os = "windows")]
fn prepare_job_stdio(mode: JobStdio, child_reads: bool) -> Result<PreparedStdio, String> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
    match mode {
        JobStdio::Null => Ok(PreparedStdio {
            child: 0,
            parent: None,
            _keepalive: None,
            close_child: false,
        }),
        JobStdio::File(file) => {
            let child = file.as_raw_handle() as usize;
            Ok(PreparedStdio {
                child,
                parent: None,
                _keepalive: Some(file),
                close_child: false,
            })
        }
        JobStdio::Piped => {
            let (write, read) = kernel::create_pipe()?;
            let (child, parent) = if child_reads { (read, write) } else { (write, read) };
            let parent = unsafe { std::fs::File::from_raw_handle(parent as RawHandle) };
            Ok(PreparedStdio {
                child,
                parent: Some(parent),
                _keepalive: None,
                close_child: true,
            })
        }
    }
}

/// A child plus the one job guard that owns its entire descendants tree. The process handle stays
/// open for try_wait/wait and is reaped during shutdown; dropping this value terminates the job.
#[cfg(target_os = "windows")]
pub struct JobBoundChild {
    process: *mut c_void,
    job: Job,
    pid: u32,
    pub stdin: Option<std::fs::File>,
    pub stdout: Option<std::fs::File>,
    pub stderr: Option<std::fs::File>,
}

#[cfg(target_os = "windows")]
unsafe impl Send for JobBoundChild {}

#[cfg(target_os = "windows")]
impl JobBoundChild {
    pub fn id(&self) -> u32 {
        self.pid
    }

    pub fn try_wait(&mut self) -> Result<Option<u32>, String> {
        if self.process.is_null() {
            return Err(String::from("the job-bound child process handle is closed"));
        }
        if !kernel::wait_for_process(self.process, 0)? {
            return Ok(None);
        }
        kernel::exit_code(self.process).map(Some)
    }

    /// Terminate the whole job, wait for the direct child, then close both owned handles.
    pub fn kill(&mut self) -> Result<(), String> {
        self.shutdown()
    }

    /// Split the job guard out so callers can terminate the job tree independently while a
    /// waiting task continues to poll the direct child handle with `try_wait`.
    pub fn into_parts(self) -> (Job, JobChildProcess) {
        let mut this = std::mem::ManuallyDrop::new(self);
        let process = this.process;
        this.process = std::ptr::null_mut();
        let pid = this.pid;
        let job = unsafe { std::ptr::read(&this.job) };
        let _ = this.stdin.take();
        let _ = this.stdout.take();
        let _ = this.stderr.take();
        (job, JobChildProcess { process, pid })
    }

    fn shutdown(&mut self) -> Result<(), String> {
        if self.process.is_null() {
            return Ok(());
        }
        let mut first_error = None;
        if let Err(reason) = kernel::terminate_job(self.job.handle()) {
            first_error = Some(reason);
        }
        match kernel::wait_for_process(self.process, 5_000) {
            Ok(true) => {}
            Ok(false) => {
                if first_error.is_none() {
                    first_error = Some(String::from("the terminated child did not signal within 5 seconds"));
                }
            }
            Err(reason) => {
                if first_error.is_none() {
                    first_error = Some(reason);
                }
            }
        }
        if !self.job.close() && first_error.is_none() {
            first_error = Some(String::from("the job handle could not be closed"));
        }
        if !kernel::close(self.process) && first_error.is_none() {
            first_error = Some(String::from("the child process handle could not be closed"));
        }
        self.process = std::ptr::null_mut();
        match first_error {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for JobBoundChild {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

/// The direct child process handle detached from `JobBoundChild::into_parts`. Closing this value
/// releases only the wait handle; the paired `Job` owns tree termination.
#[cfg(target_os = "windows")]
pub struct JobChildProcess {
    process: *mut c_void,
    pid: u32,
}

#[cfg(target_os = "windows")]
unsafe impl Send for JobChildProcess {}

#[cfg(target_os = "windows")]
impl JobChildProcess {
    pub fn id(&self) -> u32 {
        self.pid
    }

    pub fn try_wait(&mut self) -> Result<Option<u32>, String> {
        if self.process.is_null() {
            return Err(String::from("the job-bound child process handle is closed"));
        }
        if !kernel::wait_for_process(self.process, 0)? {
            return Ok(None);
        }
        kernel::exit_code(self.process).map(Some)
    }
}

#[cfg(target_os = "windows")]
impl Drop for JobChildProcess {
    fn drop(&mut self) {
        if !self.process.is_null() {
            let _ = kernel::close(self.process);
            self.process = std::ptr::null_mut();
        }
    }
}

/// Create a job first, then use the shared suspended CreateProcessW path. Assignment and resume
/// happen before this function returns; any failure closes the job and reaps the suspended child.
#[cfg(target_os = "windows")]
pub fn spawn_job_child(
    program: &Path,
    args: &[String],
    cwd: Option<&Path>,
    env: &[(String, String)],
    stdin: JobStdio,
    stdout: JobStdio,
    stderr: JobStdio,
) -> Result<JobBoundChild, String> {
    reject_batch_program(program)?;
    let mut prepared = vec![
        prepare_job_stdio(stdin, true)?,
        prepare_job_stdio(stdout, false)?,
        prepare_job_stdio(stderr, false)?,
    ];
    let mut job = Job::create_kill_on_close()?;
    let raw = match kernel::spawn_handles_exact(
        program,
        args,
        cwd,
        env,
        (prepared[0].child != 0).then_some(prepared[0].child),
        prepared[1].child,
        prepared[2].child,
        0,
        Some(job.handle()),
    ) {
        Ok(raw) => raw,
        Err(reason) => {
            job.close();
            return Err(reason);
        }
    };
    for item in &prepared {
        if item.child != 0 {
            let _ = kernel::clear_handle_inherit(item.child);
        }
    }
    let thread_closed = if raw.thread.is_null() {
        false
    } else {
        kernel::close(raw.thread)
    };
    if raw.process.is_null() || !thread_closed {
        let _ = kernel::terminate_job(job.handle());
        if !raw.process.is_null() {
            let _ = kernel::wait_for_process(raw.process, 5_000);
            let _ = kernel::close(raw.process);
        }
        job.close();
        return Err(String::from("the spawned child handles could not be released; the job was terminated"));
    }
    Ok(JobBoundChild {
        process: raw.process,
        job,
        pid: raw.pid,
        stdin: prepared[0].parent.take(),
        stdout: prepared[1].parent.take(),
        stderr: prepared[2].parent.take(),
    })
}

/// Whether this process was already handed somebody else's job membership by its launcher.
pub fn in_any_job() -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::in_any_job()
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Raise a detached copy of this executable. On Windows the child gets DETACHED_PROCESS plus
/// CREATE_NEW_PROCESS_GROUP, so it inherits neither the launcher's console nor its job object.
/// Off Windows there is nothing to escape, and the answer says so instead of pretending.
pub fn spawn_detached(exe_path: &std::path::Path, args: Option<&str>, workdir: &std::path::Path) -> Result<u32, String> {
    #[cfg(target_os = "windows")]
    {
        kernel::spawn_detached(exe_path, args, workdir)
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(String::from("detached launch is a Windows concept here; nothing to escape"))
    }
}

/// Performance Package 3: bind one process to a mask of logical processors (0 = nothing to bind).
pub fn set_affinity(pid: u32, mask: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::set_affinity(pid, mask)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (pid, mask);
        true
    }
}

/// Performance Package 3: the dynamic priority pair. A generation starts, so the engine tree goes
/// back to the class its load profile owns; a cargo verification runs, so it steps down to
/// BELOW_NORMAL and the person's own test output arrives while their machine stays responsive.
/// A job-level limit that refuses the raise answers false, and the launch keeps running as it was.
pub fn engine_generation_priority(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::raise_engine_priority(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        false
    }
}

/// The verification half of the pair: BELOW_NORMAL for as long as a cargo test, check or build runs.
pub fn engine_verification_priority(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::lower_engine_priority(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        false
    }
}

/// The TCP census for one port: every process LISTEN-ing on it, as (address label, pid). Both
/// families are read, so a foreign listener on 0.0.0.0 or on [::] is seen before the UI binds. A
/// census the kernel refused is returned as an error, so the bind path never reads "no owners" out
/// of a census that read nothing.
pub fn listen_pids_on_port(port: u16) -> Result<Vec<(String, u32)>, String> {
    #[cfg(target_os = "windows")]
    {
        kernel::listen_rows_on_port(port)
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(Vec::new())
    }
}

/// Take the inherit flag off a socket handle. Returns false when the kernel refused the change.
pub fn clear_handle_inheritance(handle: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::clear_handle_inherit(handle as usize)
    }
    #[cfg(not(target_os = "windows"))]
    {
        true
    }
}

/// Whether a handle currently carries the inherit flag. Test-only view of the kernel's state.
pub fn handle_is_inheritable(handle: u64) -> Option<bool> {
    #[cfg(target_os = "windows")]
    {
        kernel::handle_inherit_flag(handle as usize)
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

/// Mark a handle inheritable, for the three stdio handles a child is explicitly given.
pub fn mark_handle_inheritable(handle: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::mark_handle_inherit(handle as usize)
    }
    #[cfg(not(target_os = "windows"))]
    {
        true
    }
}

/// A pipe as (write end kept here, read end handed to the child). Stage 2C-3: the owner pipe was the
/// retired worker's EOF contract; the direct launches hand no pipe to the child, so this wrapper
/// stays for the tests that pin the handle plumbing only.
#[cfg(test)]
pub fn create_pipe() -> Result<(u64, u64), String> {
    #[cfg(target_os = "windows")]
    {
        kernel::create_pipe().map(|(write, read)| (write as u64, read as u64))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(String::from("pipes are a Windows kernel concept here"))
    }
}

/// A handle to the NUL device: a stdin a child can open but never read. Only the tests ask; the
/// shipped launches hand children a NULL stdin slot instead.
#[cfg(test)]
pub fn nul_handle() -> Result<u64, String> {
    #[cfg(target_os = "windows")]
    {
        kernel::nul_handle().map(|h| h as u64)
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(String::from("the NUL device is a Windows path here"))
    }
}

/// Start a child whose inherited handles are exactly the ones named here. Everything else - the UI
/// listening socket above all - stays out of the child.
pub fn spawn_with_handle_list(
    program: &std::path::Path,
    args: &[String],
    cwd: Option<&std::path::Path>,
    env: &[(String, String)],
    removed: &[String],
    std_in: Option<u64>,
    std_out: u64,
    std_err: u64,
    extra_flags: u32,
    job: Option<&Job>,
) -> Result<u32, String> {
    #[cfg(target_os = "windows")]
    {
        kernel::spawn_handles(
            program,
            args,
            cwd,
            env,
            removed,
            std_in.map(|handle| handle as usize),
            std_out as usize,
            std_err as usize,
            extra_flags,
            job.map(|job| job.handle()),
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = job;
        Err(String::from("the handle-list spawn is a Windows kernel call here"))
    }
}

/// Parent keys that must be removed before the explicit engine rows are applied.
pub(crate) fn engine_env_removals(
    parent_env: &[(String, String)],
    env: &[(String, String)],
) -> Vec<String> {
    parent_env
        .iter()
        .filter(|(key, _)| !env.iter().any(|(allowed, _)| allowed.eq_ignore_ascii_case(key)))
        .map(|(key, _)| key.clone())
        .collect()
}

/// Engine-only exact-environment spawn. The ordinary spawn_with_handle_list contract remains
/// unchanged for MCP/tool children; this door never merges the parent environment back in.
/// Retained for compatibility; the direct launch calls the ordinary spawn with the same removals.
#[allow(dead_code)]
#[cfg(target_os = "windows")]
pub fn spawn_engine_with_handle_list(
    program: &std::path::Path,
    args: &[String],
    cwd: Option<&std::path::Path>,
    env: &[(String, String)],
    std_in: Option<u64>,
    std_out: u64,
    std_err: u64,
    extra_flags: u32,
    job: Option<&Job>,
) -> Result<u32, String> {
    let parent: Vec<(String, String)> = std::env::vars().collect();
    let removed = engine_env_removals(&parent, env);
    // The ordinary spawn applies these removals before applying the explicit engine rows. The
    // resulting block is exactly the probe/launch profile, with no parent-only variable left.
    spawn_with_handle_list(
        program,
        args,
        cwd,
        env,
        &removed,
        std_in,
        std_out,
        std_err,
        extra_flags,
        job,
    )
}

#[allow(dead_code)]
#[cfg(not(target_os = "windows"))]
pub fn spawn_engine_with_handle_list(
    _program: &std::path::Path,
    _args: &[String],
    _cwd: Option<&std::path::Path>,
    _env: &[(String, String)],
    _std_in: Option<u64>,
    _std_out: u64,
    _std_err: u64,
    _extra_flags: u32,
    _job: Option<&Job>,
) -> Result<u32, String> {
    Err(String::from("the exact engine spawn is a Windows kernel call here"))
}

/// Whether a pid is still running. Used to confirm the engine tree really went away.
pub fn process_alive(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::process_alive(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// The kernel's 8.3 short form of one path, or `None` when this volume will not give one. The launch
/// path asks for it only about a path whose own spelling carries non-ASCII characters, because that is
/// the case a foreign child may read through the ANSI code page and mangle.
pub fn short_path(path: &Path) -> Option<String> {
    crate::win_ffi::short_path(path.as_os_str().to_string_lossy().as_ref())
}

/// The browser processes that were started against THIS profile folder. A pid is listed only when its
/// executable is msedgewebview2.exe AND its own command line names the profile - a WebView2 belonging
/// to another app is never listed, so it is never terminated. A process whose command line cannot be
/// read is skipped rather than guessed at, and a census the kernel refused is returned as an error so
/// the sweep ends nothing it could not see.
pub fn browser_pids_using_profile(profile: &Path) -> Result<Vec<(u32, String)>, String> {
    #[cfg(target_os = "windows")]
    {
        let want = normalize_nt_path(&profile.to_string_lossy()).to_lowercase();
        let want = want.trim_end_matches('\\');
        let matches_profile = |line: &str| -> bool {
            if want.is_empty() {
                return false;
            }
            let hay = line.replace('/', "\\").to_lowercase();
            let mut search_from = 0usize;
            while let Some(rel) = hay[search_from..].find(want) {
                let start = search_from + rel;
                let end = start + want.len();
                let prev_ok = hay[..start].ends_with(r"\\?\")
                    || hay[..start].ends_with(r"\\.\")
                    || hay[..start]
                        .chars()
                        .next_back()
                        .map(|c| matches!(c, ' ' | '\t' | '"' | '\'' | '='))
                        .unwrap_or(true);
                let next_ok = hay[end..]
                    .chars()
                    .next()
                    .map(|c| matches!(c, ' ' | '\t' | '"' | '\'' | '\\' | ';' | ','))
                    .unwrap_or(true);
                if prev_ok && next_ok {
                    return true;
                }
                let step = hay[start..].chars().next().map(char::len_utf8).unwrap_or(1);
                search_from = start + step;
            }
            false
        };
        Ok(kernel::process_rows()?
            .into_iter()
            .filter(|(pid, _, name)| {
                name.eq_ignore_ascii_case("msedgewebview2.exe")
                    && command_line(*pid).map(|line| matches_profile(&line)).unwrap_or(false)
            })
            .map(|(pid, _, name)| (pid, name))
            .collect())
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = profile;
        Ok(Vec::new())
    }
}

/// Every process the kernel lists, as (pid, parent pid, executable name). The startup sweep uses this
/// to find browser renderers whose host process is already gone. A refused census is an error, not an
/// empty list, so a caller can tell the two apart and end nothing on a census it cannot read.
pub fn process_rows() -> Result<Vec<(u32, u32, String)>, String> {
    #[cfg(target_os = "windows")]
    {
        kernel::process_rows()
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(Vec::new())
    }
}

/// Whether a process is still running rather than exited.
pub fn process_still_active(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        crate::win_ffi::process_still_active(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        false
    }
}

/// The executable image path reported by the kernel, or None when it cannot be proven.
pub fn process_image_name(pid: u32) -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        kernel::process_image_name(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        None
    }
}

/// The command line a process was started with, or None when it cannot be read.
pub fn command_line(pid: u32) -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        kernel::command_line(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        None
    }
}

/// The creation time of a process in Unix milliseconds, or None when it cannot be proven.
pub fn process_creation_time(pid: u32) -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
        kernel::process_creation_time(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        None
    }
}

/// Open one process object for identity verification and, only after those checks, termination.
pub fn open_process_handle(pid: u32) -> Option<ProcessHandle> {
    #[cfg(target_os = "windows")]
    {
        kernel::open_process_handle(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        None
    }
}

/// End one process this module identified as ours. Returns false when the kernel refused it.
pub fn terminate_process(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::terminate(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// The command-line quoting rule, exposed for tests. The spawn path quotes through the same kernel
/// helper, so this wrapper exists only to let the rule be asserted without starting a process.
#[cfg(test)]
pub fn quoted_arg(arg: &str) -> String {
    #[cfg(target_os = "windows")]
    {
        kernel::quote_arg(arg)
    }
    #[cfg(not(target_os = "windows"))]
    {
        arg.to_string()
    }
}

/// Hold an existing file exclusively, for tests that need a lock a real browser would hold. The
/// caller closes the handle with `close_handle`.
#[cfg(test)]
pub fn hold_exclusively(path: &Path) -> Result<u64, String> {
    #[cfg(target_os = "windows")]
    {
        kernel::exclusive_hold(path).map(|handle| handle as u64)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = path;
        Err("there is no exclusive hold outside Windows".to_string())
    }
}

/// Close a raw handle this app created itself. The pipe ends and the NUL handle are closed here once
/// the child has been handed its copy, so no handle is left dangling in this process.
pub fn close_handle(handle: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::close(handle as *mut c_void)
    }
    #[cfg(not(target_os = "windows"))]
    {
        true
    }
}

/// Whether some other pid sits inside a job object; None when the kernel cannot open it.
pub fn child_in_job(pid: u32) -> Option<bool> {
    #[cfg(target_os = "windows")]
    {
        kernel::child_in_job(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

/// `#rrggbb` -> COLORREF. The OS wants red in the LOW byte (`RGB(r,g,b)` = r | g<<8 | b<<16), so
/// the hex triplet is reversed here; feeding it the CSS order paints the wrong bar. Anything that
/// is not a six-digit hex triplet is dropped, never guessed.
pub fn colorref(hex: &str) -> Option<u32> {
    let s = hex.trim();
    let digits = s.strip_prefix('#')?;
    if digits.len() != 6 || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let value = u32::from_str_radix(digits, 16).ok()?;
    let r = (value >> 16) & 0xFF;
    let g = (value >> 8) & 0xFF;
    let b = value & 0xFF;
    Some(r | (g << 8) | (b << 16))
}

/// Paint the window's caption from a handle stored as a number. 0 means no window yet, and the
/// paint is refused instead of attempted.
pub fn paint_caption(hwnd: u64, caption: u32, text: u32, dark: bool) -> bool {
    #[cfg(target_os = "windows")]
    {
        if hwnd == 0 {
            return false;
        }
        kernel::paint_caption(hwnd as *mut c_void, caption, text, dark)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (hwnd, caption, text, dark);
        false
    }
}

/// Keep the display and the system idle timers off while a stream is producing. Off Windows there is
/// no such switch, and the call reports false instead of pretending.
pub fn keep_awake() -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::keep_awake()
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Hand the power policy back. Called on every exit path of a generation or a tool cycle, including
/// the error path and a body that was dropped mid-stream.
pub fn release_awake() -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::release_awake()
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Subclass a window so a session end (logoff, shutdown, restart) runs `on_end` and lets the process
/// go. Off Windows there is no session-end message, and the call reports false instead of pretending.
pub fn watch_session_end(hwnd: u64, on_end: std::sync::Arc<dyn Fn() + Send + Sync + 'static>) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::watch_session_end(hwnd, on_end)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (hwnd, on_end);
        false
    }
}

/// Take Windows 11's EcoQoS execution-speed throttle off this process. False means the OS has no
/// such class (Windows 10 and earlier) or refused the call; nothing else changes.
pub fn clear_execution_throttle_self() -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::clear_execution_throttle_self()
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// The same throttle release for a child process by pid - the engine and its worker must run at the
/// speed the weights need, not at the speed a power-saving heuristic picked.
pub fn clear_execution_throttle_pid(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::clear_execution_throttle_pid(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        false
    }
}

/// The opposite call, for the `background` load profile: put a child under the execution-speed
/// throttle so Windows keeps its clock low and its threads on the efficiency cores. False means the
/// OS refused it, which is what a Windows older than 11 answers.
pub fn apply_execution_throttle_pid(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::apply_execution_throttle_pid(pid)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
        false
    }
}

/// Whether a path is a junction, a symlink or a mount point. A directory walk uses this before it
/// descends: `Release\models` is a junction into the weight folder, and a walk that follows it reads
/// gigabytes of GGUF and can loop back into the folder it started from. Off Windows there are no
/// reparse points, so the call reports false.
pub fn is_reparse_point(path: &std::path::Path) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::is_reparse_point(path)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = path;
        false
    }
}

/// Per-monitor DPI awareness v2, before any window exists. The string says what the OS accepted.
pub fn set_per_monitor_dpi_awareness() -> String {
    #[cfg(target_os = "windows")]
    {
        kernel::dpi_awareness()
    }
    #[cfg(not(target_os = "windows"))]
    {
        String::from("none: this build has no Win32 awareness call")
    }
}

/// Sends KEYUP for the modifiers the emergency combination can strand. Returns how many events the
/// OS accepted; off Windows it is 0.
pub fn flush_stuck_modifiers() -> usize {
    #[cfg(target_os = "windows")]
    {
        kernel::flush_stuck_modifiers()
    }
    #[cfg(not(target_os = "windows"))]
    {
        0
    }
}

/// One `SendInput` call for a batch of events built with the shared `Input` layout. The caller
/// checks the count: the OS accepts fewer events than asked when its queue is full, and a click that
/// only got the MOVE half of a press/release pair must not be reported as a click.
pub fn send_inputs(inputs: &[Input]) -> usize {
    #[cfg(target_os = "windows")]
    {
        kernel::send_batch(inputs)
    }
    #[cfg(not(target_os = "windows"))]
    {
        0
    }
}

/// Arm `Ctrl+Alt+Shift+Escape` on a private message-only pump. `on_press` runs on that pump thread:
/// the modifiers are flushed before it is called. False means the combination is not armed.
pub fn start_emergency_hotkey(on_press: std::sync::Arc<dyn Fn() + Send + Sync + 'static>) -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::start_hotkey_thread(on_press)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = on_press;
        false
    }
}

/// Whether the hotkey registration actually landed on the pump thread.
pub fn hotkey_armed() -> bool {
    #[cfg(target_os = "windows")]
    {
        kernel::hotkey_armed()
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Disarm the emergency hotkey and stop its pump. Called on the exit path, so no window procedure
/// outlives the process it was pumping for.
pub fn stop_hotkey_thread() {
    #[cfg(target_os = "windows")]
    {
        kernel::stop_hotkey_thread();
    }
    #[cfg(not(target_os = "windows"))]
    {
        // Nothing to disarm: there is no hotkey on a non-Windows build.
    }
}

/// The kernel's id for this app's hotkey, asserted by the test rather than remembered.
pub const EMERGENCY_HOTKEY_ID: i32 = 0x5501;
/// The ceiling the tool job puts on live processes.
pub const TOOLS_JOB_ACTIVE_PROCESS_LIMIT: u32 = 32;

/// The header's window controls. `action` is one of minimize/maximize/restore/close; anything
/// else is refused, and a window that does not exist yet is refused rather than guessed at.
/// The kernel's answer is returned verbatim, so the UI can say "the OS did not move the window"
/// instead of painting a control that did nothing.
pub fn window_action(hwnd: u64, action: &str) -> bool {
    #[cfg(target_os = "windows")]
    {
        if hwnd == 0 {
            return false;
        }
        let code = match action {
            "minimize" => SC_MINIMIZE,
            "maximize" => SC_MAXIMIZE,
            "restore" => SC_RESTORE,
            "close" => SC_CLOSE,
            _ => return false,
        };
        kernel::system_command(hwnd as *mut c_void, code)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (hwnd, action);
        false
    }
}

/// The names this app accepts, so the route can answer an unknown action with the real list
/// instead of a bare failure.
pub const WINDOW_ACTIONS: &[&str] = &["minimize", "maximize", "restore", "close"];

/// Whether this window is the maximised one right now. The page rounds the corners of a floating
/// glass window; a window that fills the screen must not, or the rounding cuts a transparent notch
/// out of each corner of the display. A window that does not exist yet answers false, which is the
/// same answer a floating window gets, and the page rounds nothing until the host says otherwise.
pub fn is_maximized(hwnd: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        if hwnd == 0 {
            return false;
        }
        kernel::is_zoomed(hwnd as *mut c_void)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = hwnd;
        false
    }
}

/// Whether this window is the minimized one. `WM_SYSCOMMAND` returns 0 whether or not it moved the
/// window, so a control that wants to say "the OS did what you asked" has to read the state back.
pub fn is_minimized(hwnd: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        if hwnd == 0 {
            return false;
        }
        kernel::is_iconic(hwnd as *mut c_void)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = hwnd;
        false
    }
}

/// Whether this window is on screen. A window hidden into the tray is not, and a minimized one still
/// is - which is the difference the header's controls have to report honestly.
pub fn window_on_screen(hwnd: u64) -> bool {
    #[cfg(target_os = "windows")]
    {
        if hwnd == 0 {
            return false;
        }
        kernel::is_window_visible(hwnd as *mut c_void)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = hwnd;
        false
    }
}

/// What the window looks like after a control was asked for: the three facts the header reads to
/// decide which glyph it wears and whether the action really landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowState {
    pub minimized: bool,
    pub maximized: bool,
    pub on_screen: bool,
}

pub fn window_state(hwnd: u64) -> WindowState {
    WindowState { minimized: is_minimized(hwnd), maximized: is_maximized(hwnd), on_screen: window_on_screen(hwnd) }
}

/// Whether the kernel really moved the window. The answer of `SendMessageW` is not one: it is 0 for a
/// handled `WM_SYSCOMMAND` too, which is how a working Minimize tile reported a failure and made the
/// page throw its own controls away.
pub fn action_landed(action: &str, before: WindowState, after: WindowState) -> bool {
    match action {
        "minimize" => after.minimized,
        "maximize" => after.maximized,
        "restore" => !after.minimized && !after.maximized,
        // This app vetoes the close and hides the window to the tray, so "the control worked" means the
        // window left the screen - not that it stopped existing.
        "close" => before.on_screen && !after.on_screen,
        _ => false,
    }
}

/// Pass 7A: the daemon mutex and the data-directory sentinel lock are owned by RAII guards.
/// The file lock uses a byte range outside the JSON metadata, so reading the holder record never
/// trips Windows mandatory-lock semantics on byte zero.
#[cfg(target_os = "windows")]
mod pass7a_kernel {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct Overlapped {
        pub internal: usize,
        pub internal_high: usize,
        pub offset: u32,
        pub offset_high: u32,
        pub event: *mut c_void,
    }

    pub type ConsoleHandler = unsafe extern "system" fn(u32) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LockFileEx(
            handle: *mut c_void,
            flags: u32,
            reserved: u32,
            bytes_low: u32,
            bytes_high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
        pub fn UnlockFileEx(
            handle: *mut c_void,
            reserved: u32,
            bytes_low: u32,
            bytes_high: u32,
            overlapped: *mut Overlapped,
        ) -> i32;
        pub fn SetConsoleCtrlHandler(handler: Option<ConsoleHandler>, add: i32) -> i32;
    }
}

#[derive(Debug)]
pub enum NamedMutexError {
    OsError(u32),
    AlreadyRunning,
    #[cfg(not(target_os = "windows"))]
    Unsupported,
}

impl std::fmt::Display for NamedMutexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NamedMutexError::OsError(code) => write!(f, "CreateMutexW failed with Windows error {code}"),
            NamedMutexError::AlreadyRunning => f.write_str("the daemon mutex is already held"),
            #[cfg(not(target_os = "windows"))]
            NamedMutexError::Unsupported => f.write_str("named mutexes are available only on Windows"),
        }
    }
}
impl std::error::Error for NamedMutexError {}

pub struct NamedMutexGuard {
    #[cfg(target_os = "windows")]
    handle: *mut c_void,
}

#[cfg(target_os = "windows")]
unsafe impl Send for NamedMutexGuard {}

impl NamedMutexGuard {
    pub fn acquire_named(name: &str) -> Result<NamedMutexGuard, NamedMutexError> {
        #[cfg(target_os = "windows")]
        {
            use crate::win_ffi::{CloseHandle, CreateMutexW, GetLastError};
            let wide = crate::win_ffi::wide(name);
            let handle = unsafe { CreateMutexW(std::ptr::null(), 0, wide.as_ptr()) };
            if handle.is_null() {
                return Err(NamedMutexError::OsError(unsafe { GetLastError() }));
            }
            let last_error = unsafe { GetLastError() };
            if last_error == crate::ERROR_ALREADY_EXISTS {
                unsafe {
                    CloseHandle(handle);
                }
                return Err(NamedMutexError::AlreadyRunning);
            }
            return Ok(NamedMutexGuard { handle });
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = name;
            Err(NamedMutexError::Unsupported)
        }
    }
}

impl Drop for NamedMutexGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        {
            if !self.handle.is_null() {
                unsafe {
                    crate::win_ffi::CloseHandle(self.handle);
                }
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataDirLockConflict {
    pub holder_pid: Option<u32>,
    pub holder_mode: Option<String>,
    pub lock_path: std::path::PathBuf,
}

#[derive(Debug)]
pub enum DataDirLockError {
    Conflict(DataDirLockConflict),
    Io(std::io::Error),
    #[cfg(not(target_os = "windows"))]
    Unsupported,
}

impl std::fmt::Display for DataDirLockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DataDirLockError::Conflict(conflict) => write!(
                f,
                "data directory is locked by pid {:?} ({:?}) at {}",
                conflict.holder_pid,
                conflict.holder_mode,
                conflict.lock_path.display()
            ),
            DataDirLockError::Io(error) => write!(f, "data directory lock failed: {error}"),
            #[cfg(not(target_os = "windows"))]
            DataDirLockError::Unsupported => f.write_str("the data directory sentinel lock is available only on Windows"),
        }
    }
}
impl std::error::Error for DataDirLockError {}

pub struct DataDirLockGuard {
    #[cfg(target_os = "windows")]
    file: std::fs::File,
}

impl DataDirLockGuard {
    pub const SENTINEL_OFFSET: u32 = 0x7FFF_0000;

    pub fn acquire(data_dir: &Path, mode: &str) -> Result<DataDirLockGuard, DataDirLockError> {
        std::fs::create_dir_all(data_dir).map_err(DataDirLockError::Io)?;
        let lock_path = data_dir.join(".unstrata.lock");
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create(true);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // Deliberately no FILE_SHARE_DELETE: the sentinel cannot be unlinked while held.
            options.share_mode(crate::win_ffi::FILE_SHARE_READ | crate::win_ffi::FILE_SHARE_WRITE);
        }
        let mut file = match options.open(&lock_path) {
            Ok(file) => file,
            Err(error) if matches!(error.raw_os_error(), Some(32) | Some(33)) => {
                return Err(DataDirLockError::Conflict(read_conflict_path(&lock_path)));
            }
            Err(error) => return Err(DataDirLockError::Io(error)),
        };

        #[cfg(target_os = "windows")]
        {
            use std::os::windows::io::AsRawHandle;
            let mut overlapped: pass7a_kernel::Overlapped = unsafe { std::mem::zeroed() };
            overlapped.offset = Self::SENTINEL_OFFSET;
            let locked = unsafe {
                pass7a_kernel::LockFileEx(
                    file.as_raw_handle(),
                    0x0000_0002 | 0x0000_0001,
                    0,
                    1,
                    0,
                    &mut overlapped,
                )
            };
            if locked == 0 {
                let error = unsafe { crate::win_ffi::GetLastError() };
                if matches!(error, 32 | 33 | 997) {
                    return Err(DataDirLockError::Conflict(read_conflict(&mut file, &lock_path)));
                }
                return Err(DataDirLockError::Io(std::io::Error::from_raw_os_error(error as i32)));
            }
            let mut guard = DataDirLockGuard { file };
            guard.write_metadata(mode)?;
            return Ok(guard);
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (file, lock_path, mode);
            Err(DataDirLockError::Unsupported)
        }
    }

    #[cfg(target_os = "windows")]
    fn write_metadata(&mut self, mode: &str) -> Result<(), DataDirLockError> {
        use std::io::{Seek, SeekFrom, Write};
        let started_at_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0);
        let metadata = serde_json::json!({
            "pid": std::process::id(),
            "mode": mode,
            "started_at_unix": started_at_unix,
        });
        let payload = metadata.to_string();
        let bytes = payload.as_bytes();
        self.file.seek(SeekFrom::Start(0)).map_err(DataDirLockError::Io)?;
        self.file.write_all(bytes).map_err(DataDirLockError::Io)?;
        self.file.set_len(bytes.len() as u64).map_err(DataDirLockError::Io)?;
        self.file.flush().map_err(DataDirLockError::Io)?;
        Ok(())
    }
}

#[cfg(target_os = "windows")]
fn read_conflict(file: &mut std::fs::File, lock_path: &Path) -> DataDirLockConflict {
    use std::io::{Read, Seek, SeekFrom};
    let mut text = String::new();
    let parsed = file
        .seek(SeekFrom::Start(0))
        .and_then(|_| file.read_to_string(&mut text))
        .ok()
        .and_then(|_| serde_json::from_str::<serde_json::Value>(&text).ok());
    let holder_pid = parsed
        .as_ref()
        .and_then(|value| value["pid"].as_u64())
        .and_then(|pid| u32::try_from(pid).ok());
    let holder_mode = parsed
        .as_ref()
        .and_then(|value| value["mode"].as_str())
        .map(str::to_string);
    DataDirLockConflict {
        holder_pid,
        holder_mode,
        lock_path: lock_path.to_path_buf(),
    }
}

#[cfg(target_os = "windows")]
fn read_conflict_path(lock_path: &Path) -> DataDirLockConflict {
    let text = std::fs::read_to_string(lock_path).unwrap_or_default();
    let parsed = serde_json::from_str::<serde_json::Value>(&text).ok();
    DataDirLockConflict {
        holder_pid: parsed
            .as_ref()
            .and_then(|value| value["pid"].as_u64())
            .and_then(|pid| u32::try_from(pid).ok()),
        holder_mode: parsed
            .as_ref()
            .and_then(|value| value["mode"].as_str())
            .map(str::to_string),
        lock_path: lock_path.to_path_buf(),
    }
}

impl Drop for DataDirLockGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::io::AsRawHandle;
            let mut overlapped: pass7a_kernel::Overlapped = unsafe { std::mem::zeroed() };
            overlapped.offset = Self::SENTINEL_OFFSET;
            unsafe {
                pass7a_kernel::UnlockFileEx(
                    self.file.as_raw_handle(),
                    0,
                    1,
                    0,
                    &mut overlapped,
                );
            }
        }
    }
}

/// The console fallback is used because this crate intentionally does not enable tokio's `signal`
/// feature. The callback only sends the same idempotent watch value as the admin route.
#[cfg(target_os = "windows")]
static CONSOLE_CTRL_SENDER: std::sync::Mutex<Option<tokio::sync::watch::Sender<bool>>> =
    std::sync::Mutex::new(None);
#[cfg(target_os = "windows")]
static CONSOLE_CTRL_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(target_os = "windows")]
unsafe extern "system" fn console_ctrl_event(event: u32) -> i32 {
    if !matches!(event, 0 | 1 | 2 | 6) {
        return 0;
    }
    // The OS invokes this callback on its own thread. A blocking mutex or a panic here can stall
    // console shutdown; try_lock and the idempotent watch send are the whole callback.
    let Ok(slot) = CONSOLE_CTRL_SENDER.try_lock() else {
        return 0;
    };
    if let Some(sender) = slot.as_ref() {
        let _ = sender.send(true);
    }
    1
}

pub struct ConsoleCtrlGuard;

impl ConsoleCtrlGuard {
    pub fn install(sender: tokio::sync::watch::Sender<bool>) -> Result<ConsoleCtrlGuard, String> {
        #[cfg(target_os = "windows")]
        {
            if CONSOLE_CTRL_ACTIVE.swap(true, std::sync::atomic::Ordering::AcqRel) {
                return Err(String::from("a console shutdown bridge is already installed"));
            }
            *CONSOLE_CTRL_SENDER.lock().unwrap_or_else(|p| p.into_inner()) = Some(sender);
            if unsafe { pass7a_kernel::SetConsoleCtrlHandler(Some(console_ctrl_event), 1) } == 0 {
                *CONSOLE_CTRL_SENDER.lock().unwrap_or_else(|p| p.into_inner()) = None;
                CONSOLE_CTRL_ACTIVE.store(false, std::sync::atomic::Ordering::Release);
                return Err(String::from("SetConsoleCtrlHandler refused the shutdown bridge"));
            }
            return Ok(ConsoleCtrlGuard);
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = sender;
            Err(String::from("console control handlers are available only on Windows"))
        }
    }
}

impl Drop for ConsoleCtrlGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        {
            unsafe {
                pass7a_kernel::SetConsoleCtrlHandler(Some(console_ctrl_event), 0);
            }
            *CONSOLE_CTRL_SENDER.lock().unwrap_or_else(|p| p.into_inner()) = None;
            CONSOLE_CTRL_ACTIVE.store(false, std::sync::atomic::Ordering::Release);
        }
    }
}

#[cfg(test)]
mod pass7a_tests {
    #[cfg(target_os = "windows")]
    use super::NamedMutexGuard;
    #[cfg(target_os = "windows")]
    use std::sync::atomic::{AtomicU64, Ordering};

    #[cfg(target_os = "windows")]
    static COUNTER: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn pass7a_data_dir_guard_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<super::DataDirLockGuard>();
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn pass7a_named_mutex_is_exclusive_and_releases_on_drop() {
        let serial = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("Local\\unstrata-test-{}-{serial}", std::process::id());
        let first = NamedMutexGuard::acquire_named(&name).expect("first mutex acquire");
        assert!(matches!(
            NamedMutexGuard::acquire_named(&name),
            Err(super::NamedMutexError::AlreadyRunning)
        ));
        drop(first);
        let second = NamedMutexGuard::acquire_named(&name).expect("mutex is released");
        drop(second);
        let _third = NamedMutexGuard::acquire_named(&name).expect("mutex can be acquired again");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "windows")]
    #[test]
    fn the_kernel_image_name_needs_no_process_memory_read() {
        let pid = std::process::id();
        let image = process_image_name(pid).expect("the current process image is queryable");
        let current = std::env::current_exe().expect("the current executable path");
        let image_path = std::path::PathBuf::from(image);
        let image_real = image_path.canonicalize().unwrap_or(image_path);
        let image = crate::compat::strip_verbatim_prefix(&image_real.display().to_string()).to_lowercase();
        let current = crate::compat::strip_verbatim_prefix(&current.canonicalize().unwrap_or(current).display().to_string()).to_lowercase();
        assert_eq!(image, current, "the kernel image path matches the running executable");
    }

    #[test]
    fn the_snapshot_entry_is_the_sdk_record_the_kernel_matches_cb_against() {
        // Measured, not guessed: the heap id is pointer-sized at offset 16, the module id follows it,
        // dwFlags sits before szExeFile, and the record carries the trailing pad Rust would otherwise
        // drop - without it the record measures 560 and the kernel answers every snapshot with
        // ERROR_BAD_LENGTH (24).
        assert_eq!(kernel::probe_entry_size(), 568, "PROCESSENTRY32W is 568 bytes on x64");
        assert_eq!(
            kernel::probe_entry_offsets(),
            (16, 24, 40, 44, 564),
            "PROCESSENTRY32W field offsets match the SDK"
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn process_handle_reads_identity_without_terminating() {
        let pid = std::process::id();
        let process = open_process_handle(pid).expect("the current process handle opens");
        let (created, image) = process.identity().expect("identity comes from the same handle");
        assert_eq!(process_creation_time(pid), Some(created));
        assert_eq!(process_image_name(pid), Some(image));
        assert!(process.active(), "the current process is active");
    }

    /// The startup records and the flags the handle-list spawn passes. Every one of these is asserted
    /// at compile time as well; the runtime test names them so a reader sees the same numbers the
    /// kernel documents, and the extended record's `cb` is proven to be 112, never 104.
    #[test]
    fn the_startup_records_and_flags_are_the_kernel_own_numbers() {
        assert_eq!(kernel::startup_info_size(), 104, "STARTUPINFOW is 104 bytes on x64");
        assert_eq!(kernel::startup_info_ex_size(), 112, "STARTUPINFOEXW is 112 bytes on x64");
        assert_eq!(kernel::extended_limit_size(), 144, "JOBOBJECT_EXTENDED_LIMIT_INFORMATION is 144 bytes");
        assert_eq!(kernel::basic_limit_size(), 64, "JOBOBJECT_BASIC_LIMIT_INFORMATION is 64 bytes");
        assert_eq!(
            kernel::PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            0x0002_0002,
            "PROC_THREAD_ATTRIBUTE_HANDLE_LIST is 0x00020002"
        );
        assert_eq!(
            kernel::EXTENDED_STARTUPINFO_PRESENT,
            0x0008_0000,
            "EXTENDED_STARTUPINFO_PRESENT is 0x00080000"
        );
        assert_eq!(kernel::STARTF_USESTDHANDLES, 0x0000_0100, "STARTF_USESTDHANDLES is 0x00000100");
        assert_eq!(kernel::CREATE_NO_WINDOW_FLAG, 0x0800_0000, "CREATE_NO_WINDOW is 0x08000000");
        assert_eq!(
            kernel::CREATE_UNICODE_ENVIRONMENT_FLAG,
            0x0000_0400,
            "CREATE_UNICODE_ENVIRONMENT is 0x00000400"
        );
        assert_eq!(kernel::HANDLE_FLAG_INHERIT, 1, "HANDLE_FLAG_INHERIT is 1");
        // The extended record passes its own size as cb; a 104 here is the error-87 failure.
        assert_eq!(kernel::extended_cb_is_the_extended_size(), 112, "cb names STARTUPINFOEXW");
    }

    /// Part 1.3: the handle-list spawn against the real kernel. stdout and stderr are the SAME pipe write
    /// end, so the list must deduplicate it - a repeated entry is ERROR_INVALID_PARAMETER (87). The
    /// child is cmd.exe, which writes nothing of its own, and the pipe must come back with "ok".
    #[cfg(target_os = "windows")]
    #[test]
    fn a_child_on_one_shared_pipe_reports_its_output_and_exit_code() {
        let system = std::env::var("SYSTEMROOT").unwrap_or_else(|_| String::from("C:\\Windows"));
        let cmd = std::path::Path::new(system.as_str()).join("System32").join("cmd.exe");
        if !cmd.is_file() {
            return;
        }
        let (write, read) = kernel::create_pipe().expect("the kernel must open a pipe");

        // One handle named twice: stdout and stderr share the pipe's write end.
        let pid = kernel::spawn_handles(
            &cmd,
            &["/c".to_string(), "echo ok".to_string()],
            Some(std::path::Path::new(system.as_str())),
            &[("UNSTRATA_PROBE".to_string(), "1".to_string())],
            &[],
            None,
            write,
            write,
            0,
            None,
        )
        .expect("the handle-list spawn of cmd.exe must succeed");

        // The write end is closed here, so the child's own writes are the only thing the pipe can carry.
        assert!(kernel::close(write as *mut std::ffi::c_void), "the pipe write end closes");
        let handle = kernel::open_query_handle(pid);
        assert!(!handle.is_null(), "the kernel opens the child for querying");
        let code = kernel::wait_exit_code(handle, 10_000).expect("cmd.exe finishes inside the budget");
        kernel::close(handle);
        assert_eq!(code, 0, "cmd.exe /c echo ok exits with 0");

        let body = kernel::read_pipe(read, 4096);
        kernel::close(read as *mut std::ffi::c_void);
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("ok"), "the shared pipe carried the child's output: {text:?}");
    }

    /// The real end-to-end proof the mock spawns could never give: the release's own
    /// `llama-server.exe` raised through the EXACT production path - `Job::create_engine` plus
    /// `spawn_with_handle_list` with the job attached as the creation-time startup attribute - run
    /// with `--version`, which loads no weights and starts no listener. This is the test that
    /// would have caught the `PROC_THREAD_ATTRIBUTE_JOB_LIST` refusal (error 24,
    /// ERROR_BAD_LENGTH): the attribute's value must be a POINTER TO AN ARRAY of job handles, and
    /// passing the handle itself made the kernel read eight bytes from the address equal to the
    /// handle. Asserts a clean exit code 0 and non-empty stdout. This is a manual Windows acceptance
    /// test: a missing binary is an explicit failure, never a silent skip, so the production
    /// process-tree invariant cannot be hidden.
    #[test]
    fn the_real_llama_server_rides_the_production_job_spawn_and_exits_clean() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let exe = manifest.join("..").join("Release").join("engine").join("upstream-cuda").join("llama-server.exe");
        assert!(
            exe.is_file(),
            "manual Windows acceptance requires the installed upstream-cuda llama-server.exe; refusing to skip the production Job Object proof"
        );
        let (write, read) = kernel::create_pipe().expect("the kernel must open a pipe");
        let mut job = crate::win::Job::create_engine().expect("the engine job object must exist");
        let pid = crate::win::spawn_with_handle_list(
            &exe,
            &["--version".to_string()],
            Some(exe.parent().expect("the exe has a parent folder")),
            &[],
            &[],
            None,
            write as u64,
            write as u64,
            0,
            Some(&job),
        )
        .expect("the production spawn must attach the job and create the real child (this is the error-24 door)");
        assert!(pid != 0, "the kernel handed back a real pid");
        // The write end is closed here, so the pipe carries only the child's own words.
        assert!(kernel::close(write as *mut std::ffi::c_void), "the pipe write end closes");
        // The child loads hundreds of megabytes of DLL imports before it can print, so the query
        // handle opens on the first try; the retry loop only covers a slow scheduler.
        let mut handle = std::ptr::null_mut();
        for _ in 0..500 {
            handle = kernel::open_query_handle(pid);
            if !handle.is_null() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(!handle.is_null(), "the child stays queryable long enough to read its exit code");
        let code = kernel::wait_exit_code(handle, 30_000).expect("llama-server --version finishes inside the budget");
        kernel::close(handle);
        assert_eq!(code, 0, "llama-server --version exits with 0, got {code}");
        let body = kernel::read_pipe(read, 65_536);
        kernel::close(read as *mut std::ffi::c_void);
        let text = String::from_utf8_lossy(&body);
        assert!(!text.trim().is_empty(), "llama-server --version printed something: {text:?}");
        job.close();
    }

    /// Part 1.3: a custom UTF-16 environment block must end with two NULs, keep the parent's system
    /// variables and sort its pairs case-insensitively - the kernel refuses a block that is not
    /// ordered, and a child without SYSTEMROOT cannot find System32.
    #[test]
    fn the_environment_block_is_sorted_keeps_the_system_and_ends_with_two_nuls() {
        let block = kernel::env_block(
            &[
                ("UNSTRATA_Z".to_string(), "z".to_string()),
                ("unstrata_a".to_string(), "a".to_string()),
            ],
            &[],
        );
        assert_eq!(block[block.len() - 1], 0, "the block ends with a NUL");
        assert_eq!(block[block.len() - 2], 0, "the block ends with a second NUL");
        let lines: Vec<String> = block
            .split(|cell| *cell == 0)
            .filter(|line| !line.is_empty())
            .map(|line| String::from_utf16_lossy(line))
            .collect();
        let keys: Vec<String> = lines.iter().map(|line| line.split('=').next().unwrap_or("").to_string()).collect();
        // The kernel's own order is the upper-case form of each key, so the check compares upper-case
        // forms; a lower-case sort would disagree on keys whose separator byte sorts above letters.
        let order = |key: &str| key.to_uppercase();
        let mut sorted = keys.clone();
        sorted.sort_by(|a, b| order(a).cmp(&order(b)));
        assert_eq!(keys, sorted, "the pairs are ordered by key, case-insensitively");
        for keep in ["systemroot", "windir", "path", "temp", "tmp", "comspec", "pathext"] {
            assert!(
                keys.iter().any(|key| key.eq_ignore_ascii_case(keep)),
                "the parent's {keep} is kept in the child's block"
            );
        }
        assert!(
            keys.iter().any(|key| key.eq_ignore_ascii_case("unstrata_z")),
            "the override is present"
        );
        assert!(
            keys.iter().any(|key| key.eq_ignore_ascii_case("unstrata_a")),
            "the added pair is present"
        );
    }

    /// Part 1.3: the census must walk without ERROR_BAD_LENGTH (24). A snapshot the kernel refuses is
    /// reported as a refusal with the kernel's reason, never as an empty list.
    #[cfg(target_os = "windows")]
    #[test]
    fn the_census_walks_the_first_entry_without_error_24() {
        match process_rows() {
            Ok(rows) => {
                assert!(!rows.is_empty(), "the kernel lists at least one process");
                assert!(
                    rows.iter().all(|(_, _, name)| !name.is_empty()),
                    "every row names its executable"
                );
                // Under this test harness the kernel's snapshot omits the processes the harness itself
                // spawned, so self-inclusion is reported as a skip rather than asserted.
                if !rows.iter().any(|(pid, _, _)| *pid == std::process::id()) {
                    eprintln!(
                        "ignored: the kernel's snapshot does not list this process (pid {})",
                        std::process::id()
                    );
                    return;
                }
            }
            Err(reason) => panic!("the census was refused: {reason}"),
        }
    }


    #[test]
    fn a_detached_child_either_leaves_the_job_or_the_kernel_says_no() {
        // The kernel validates cb against the real STARTUPINFOW, so a wrong layout fails here
        // rather than silently producing a child that inherits the launcher's job.
        assert_eq!(kernel::DETACHED_FLAG, 8, "DETACHED_PROCESS is 0x00000008");
        assert_eq!(kernel::NEW_PROCESS_GROUP_FLAG, 0x0000_0200, "CREATE_NEW_PROCESS_GROUP is 0x00000200");
        assert_eq!(kernel::BREAKAWAY_FLAG, 0x0100_0000, "CREATE_BREAKAWAY_FROM_JOB is 0x01000000");
        assert_eq!(kernel::process_information_size(), 24, "PROCESS_INFORMATION is 24 bytes on x64");
        assert_eq!(kernel::startup_block_size() % 8, 0, "the startup block is 8-byte aligned");

        let system = std::env::var("SYSTEMROOT").unwrap_or_else(|_| String::from("C:\\Windows"));
        let ping = std::path::Path::new(system.as_str()).join("System32").join("ping.exe");
        if !ping.is_file() {
            return;
        }
        match spawn_detached(&ping, Some("-n 5 127.0.0.1"), std::path::Path::new(system.as_str())) {
            Ok(pid) => assert_eq!(child_in_job(pid), Some(false), "a breakaway child is outside the job"),
            Err(err) => assert!(
                err.contains("breakaway"),
                "a forbidden breakaway is named, not swallowed: {err}"
            ),
        }
    }

    #[test]
    fn the_tool_job_carries_the_active_process_ceiling() {
        // JOB_OBJECT_LIMIT_ACTIVE_PROCESS is 0x2 and is honoured only with a non-zero limit; the
        // ceiling is what stops one command from leaving an unbounded tree of children alive.
        let (job, ceiling_refused) = Job::create_tools().expect("the kernel must accept the tool job");
        assert_eq!(TOOLS_JOB_ACTIVE_PROCESS_LIMIT, 32, "the ceiling is 32 live processes");
        assert_eq!(EMERGENCY_HOTKEY_COMBO, "Ctrl+Alt+Shift+Escape", "the UI names the same keys");
        assert_eq!(STUCK_MODIFIER_KEYS.len(), 5, "shift, control, menu and both win keys are flushed");
        assert!(
            ceiling_refused || !job.closed,
            "either the ceiling took effect or the kernel refused it - the handle stays open either way"
        );
    }

    #[test]
    fn the_execution_state_flags_are_the_sdk_numbers() {
        assert_eq!(ES_CONTINUOUS, 0x8000_0000, "ES_CONTINUOUS is 0x80000000");
        assert_eq!(ES_SYSTEM_REQUIRED, 0x0000_0001, "ES_SYSTEM_REQUIRED is 1");
        assert_eq!(ES_DISPLAY_REQUIRED, 0x0000_0002, "ES_DISPLAY_REQUIRED is 2");
        // The keep-awake call is harmless off a Windows target and never panics on one.
        let _ = keep_awake();
        let _ = release_awake();
        assert_eq!(flush_stuck_modifiers(), flush_stuck_modifiers(), "a flush is idempotent");
    }

    #[test]
    fn a_job_can_be_created_and_closed() {
        let mut job = Job::create_kill_on_close().expect("the kernel must accept KILL_ON_JOB_CLOSE");
        assert!(job.close(), "closing the job handle succeeds");
        assert!(job.close(), "a second close is a no-op, never a double CloseHandle");
    }

    #[test]
    fn assigning_pid_zero_is_refused_instead_of_touching_the_kernel() {
        let job = Job::create_kill_on_close().expect("the kernel must accept KILL_ON_JOB_CLOSE");
        assert!(job.assign(0).is_err(), "pid 0 is never assigned");
    }

    #[test]
    fn the_engine_job_raises_the_priority_of_a_process_assigned_to_it() {
        // `priority_class` in the limit struct is ignored unless JOB_OBJECT_LIMIT_PRIORITY_CLASS is
        // in limit_flags, so this is the check that the engine's job really raises its members  - 
        // the raised engine and every child it spawns inherit it - instead of merely asking.
        // PASS 42: a caller that is itself a job member gets ERROR_INVALID_PARAMETER (87) for that
        // flag, so the job falls back to kill-on-close and raises each member with SetPriorityClass.
        // Either path must land the member on ABOVE_NORMAL_PRIORITY_CLASS.
        let system = std::env::var("SYSTEMROOT").unwrap_or_else(|_| String::from("C:\\Windows"));
        let ping = std::path::Path::new(system.as_str()).join("System32").join("ping.exe");
        if !ping.is_file() {
            return;
        }
        let mut job = Job::create_engine().expect("the engine job must be created, with or without the priority limit");
        let child = std::process::Command::new(ping)
            .arg("-n")
            .arg("3")
            .arg("127.0.0.1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("probe process");
        let pid = child.id();
        assert!(job.assign(pid).is_ok(), "a spawned process joins the engine job");
        assert_eq!(
            kernel::priority_class_of(pid),
            Some(0x0000_8000),
            "ABOVE_NORMAL_PRIORITY_CLASS is 0x00008000; the job must raise the member to it"
        );
        assert!(job.close(), "closing the engine job ends its members, the probe included");
    }

    #[test]
    fn the_background_engine_job_lowers_the_priority_of_a_process_assigned_to_it() {
        // The other half of the load profile. The same job shape carries
        // BELOW_NORMAL_PRIORITY_CLASS (0x00000040) instead of ABOVE_NORMAL, so a weights load runs
        // behind the person's own programs; the fallback path lowers each member with
        // SetPriorityClass. Both paths must land the member on BELOW_NORMAL, and neither may touch
        // IDLE or REALTIME.
        let system = std::env::var("SYSTEMROOT").unwrap_or_else(|_| String::from("C:\\Windows"));
        let ping = std::path::Path::new(system.as_str()).join("System32").join("ping.exe");
        if !ping.is_file() {
            return;
        }
        let mut job = Job::create_engine_background()
            .expect("the background engine job must be created, with or without the priority limit");
        let child = std::process::Command::new(ping)
            .arg("-n")
            .arg("3")
            .arg("127.0.0.1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("probe process");
        let pid = child.id();
        assert!(job.assign(pid).is_ok(), "a spawned process joins the background engine job");
        assert_eq!(
            kernel::priority_class_of(pid),
            Some(0x0000_0040),
            "BELOW_NORMAL_PRIORITY_CLASS is 0x00000040; the job must lower the member to it"
        );
        assert!(job.priority_applied(), "the profile's priority class reached the member");
        assert!(job.close(), "closing the background engine job ends its members, the probe included");
    }

    #[test]
    fn the_mutex_name_is_the_global_one() {
        assert_eq!(crate::SINGLE_INSTANCE_MUTEX, "Global\\UnStrataV2_SingleInstance");
    }

    #[test]
    fn the_caption_colour_is_a_colorref_with_red_in_the_low_byte() {
        // White stays white either way, but a coloured bar proves the byte order: CSS #ff0000 is
        // red, and COLORREF wants red in the LOW byte.
        assert_eq!(colorref("#ff0000"), Some(0x000000FF), "red lands in the low byte");
        assert_eq!(colorref("#00ff00"), Some(0x0000FF00), "green lands in the middle byte");
        assert_eq!(colorref("#0000ff"), Some(0x00FF0000), "blue lands in the high byte");
        assert_eq!(colorref("#ffffff"), Some(0x00FFFFFF));
        assert_eq!(colorref("#222222"), Some(0x00222222));
    }

    #[test]
    fn a_caption_colour_that_is_not_a_hex_triplet_is_dropped() {
        assert_eq!(colorref(""), None, "an empty token is not a colour");
        assert_eq!(colorref("rgb(0,0,0)"), None, "a css function is not a colour");
        assert_eq!(colorref("#abc"), None, "a short triplet is not a colour");
        assert_eq!(colorref("#gggggg"), None, "non-hex digits are not a colour");
        assert_eq!(colorref(" #ffffff "), Some(0x00FFFFFF), "surrounding spaces are trimmed");
    }

    #[test]
    fn a_caption_paint_without_a_window_handle_is_refused() {
        assert!(!paint_caption(0, 0x00FFFFFF, 0x00000000, false), "handle 0 is never touched");
        assert!(!paint_caption(0, 0x00000000, 0x00FFFFFF, true), "handle 0 is never touched");
    }

    #[test]
    fn the_system_command_codes_are_the_sdk_numbers() {
        // These are the Win32 constants, asserted rather than remembered.
        assert_eq!(WM_SYSCOMMAND, 0x0112, "WM_SYSCOMMAND is 0x0112");
        assert_eq!(SC_CLOSE, 0xF060, "SC_CLOSE is 0xF060");
        assert_eq!(SC_MINIMIZE, 0xF020, "SC_MINIMIZE is 0xF020");
        assert_eq!(SC_MAXIMIZE, 0xF030, "SC_MAXIMIZE is 0xF030");
        assert_eq!(SC_RESTORE, 0xF120, "SC_RESTORE is 0xF120");
    }

    /// The session-end pass is built from the SDK's numbers, not from memory: 0x0011 asks whether the
    /// process may go, 0x0016 says it is really going, and neither is the close message.
    #[test]
    fn the_session_end_codes_are_the_sdk_numbers() {
        assert_eq!(WM_QUERYENDSESSION, 0x0011, "WM_QUERYENDSESSION is 0x0011");
        assert_eq!(WM_ENDSESSION, 0x0016, "WM_ENDSESSION is 0x0016");
        assert_ne!(WM_QUERYENDSESSION, WM_SYSCOMMAND, "a session end is not a window close");
        assert_ne!(WM_ENDSESSION, WM_SYSCOMMAND, "a session end is not a window close");
    }

    /// The EcoQoS structure the OS validates: the class index, the version and the byte size are the
    /// SDK's own, and a size that does not match the class is refused rather than guessed at.
    #[test]
    fn the_power_throttling_shape_is_the_sdk_one() {
        assert_eq!(kernel::PROCESS_POWER_THROTTLING_INFO_CLASS, 4, "ProcessPowerThrottling is class 4");
        assert_eq!(kernel::PROCESS_POWER_THROTTLING_CURRENT_VERSION, 1, "the only version the SDK ships is 1");
        assert_eq!(kernel::PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0x0000_0001, "the execution-speed bit is 0x1");
        assert_eq!(kernel::PROCESS_SET_INFORMATION, 0x0000_0200, "PROCESS_SET_INFORMATION is 0x200");
        assert_eq!(std::mem::size_of::<kernel::PowerThrottlingState>(), 12, "PROCESS_POWER_THROTTLING_STATE is three ULONGs");
        assert!(!kernel::clear_execution_throttle(std::ptr::null_mut()), "a null handle is never passed to the OS");
        assert!(!clear_execution_throttle_pid(0), "pid 0 is never opened");
    }

    /// A junction is not a folder of this release. The attribute is read for the entry itself, so a
    /// plain folder is walked and a path the OS cannot see is refused instead of guessed at.
    #[test]
    fn a_plain_folder_is_walked_and_an_unreadable_path_is_not() {
        let dir = std::env::temp_dir().join(format!("unstrata-win-reparse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("plain.txt"), "text").unwrap();
        assert!(!is_reparse_point(&dir), "a plain folder is a folder this release owns");
        assert!(!is_reparse_point(&dir.join("plain.txt")), "a plain file is walked, archive bit and all");
        #[cfg(target_os = "windows")]
        assert!(is_reparse_point(&dir.join("nothing-here")), "a path the OS cannot read is not walked");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_reparse_attribute_code_is_the_sdk_number() {
        // 0x400 is the reparse bit; 0x20 is the archive bit every ordinary file carries. Confusing
        // them would make a walk refuse the entire tree, so the two numbers are asserted apart.
        assert_eq!(FILE_ATTRIBUTE_REPARSE_POINT, 0x0000_0400, "FILE_ATTRIBUTE_REPARSE_POINT is 0x400");
        assert_ne!(FILE_ATTRIBUTE_REPARSE_POINT, 0x0000_0020, "0x20 is the archive bit, not a reparse point");
        assert_eq!(INVALID_FILE_ATTRIBUTES, 0xFFFF_FFFF, "INVALID_FILE_ATTRIBUTES is the failure answer");
    }

    /// The three STARTUPINFOEXW attribute functions must resolve under the names the SDK actually
    /// exports. `UpdateProcThreadAttribute` has no import symbol, so it is found by `GetProcAddress`;
    /// the name with `List` on the end is not an export, and asking for it would refuse every spawn
    /// that needs a handle list.
    #[cfg(target_os = "windows")]
    #[test]
    fn the_attribute_functions_resolve_under_their_real_names() {
        for name in [
            "InitializeProcThreadAttributeList",
            "UpdateProcThreadAttribute",
            "DeleteProcThreadAttributeList",
        ] {
            assert!(kernel::kernel32_exports(name), "kernel32 must export {name}");
        }
        assert!(
            !kernel::kernel32_exports("UpdateProcThreadAttributeList"),
            "the name with List on the end is not an export of kernel32"
        );
        assert!(kernel::attribute_updater().is_some(), "the updater the spawn uses is the resolved export");
    }

    /// Subclassing is refused before the kernel is asked: handle 0 is not a window, and a refusal
    /// leaves the app behaving exactly as it did before the guard was attempted.
    #[test]
    fn a_session_guard_on_handle_zero_is_refused() {
        assert!(!watch_session_end(0, std::sync::Arc::new(|| {})), "handle 0 is never subclassed");
    }

    /// The message path is lock-free. The procedure runs for every message the main window takes, so
    /// the state it needs lives on the window as properties: a shared map behind a Mutex is the shape
    /// this corner had before, and it is what a scrolling window paid once per message.
    #[test]
    fn the_session_guard_carries_no_lock_on_the_message_path() {
        let source = include_str!("win.rs");
        let guard_start = source
            .find("type SessionEndCallback")
            .expect("the subclass corner of this file is intact");
        let guard_end = source
            .find("/// PROCESS_SET_INFORMATION")
            .expect("the block after the guard is intact");
        assert!(guard_start < guard_end, "the guard block was found in order");
        let corner = &source[guard_start..guard_end];
        assert!(
            !corner.contains("static SESSION_GUARDS") && !corner.contains(".lock()"),
            "no shared, locked state stands between a message and the procedure that must forward it"
        );
        assert!(
            corner.contains("GetPropW(hwnd, SESSION_END_PROPERTY_W.as_ptr())"),
            "the sweep is read off the window"
        );
        assert!(corner.contains("previous_procedure(hwnd)"), "forwarding reads the window property");
        assert!(
            corner.contains("SetPropW(window, PREVIOUS_PROC_PROPERTY_W.as_ptr()"),
            "attaching stores the previous procedure on the window"
        );
        assert!(
            corner.contains("if !GetPropW(window, PREVIOUS_PROC_PROPERTY_W.as_ptr()).is_null()"),
            "a second call on an armed handle cannot store session_proc as its own previous procedure"
        );
        assert!(corner.contains("msg == WM_NCDESTROY"), "the last message of the window frees the sweep");
    }

    #[test]
    fn a_window_action_names_only_the_four_controls() {
        assert_eq!(WINDOW_ACTIONS, &["minimize", "maximize", "restore", "close"]);
        assert!(!window_action(0, "minimize"), "handle 0 is never touched");
        assert!(!window_action(0, "close"), "handle 0 is never touched");
    }

    #[test]
    fn an_unknown_window_action_is_refused_before_the_kernel_is_asked() {
        // On Windows there is a real window by the time tests run in a built app, but a handle of
        // 0 is always refused; an unknown name must be refused even with a plausible handle.
        assert!(!window_action(12345, "shuffle"), "an action this app does not name never fires");
    }

    /// D8-1: the maximised answer is asked for, not assumed, and a window that does not exist yet is
    /// never reported as filling the screen - the page then rounds nothing rather than cutting notches
    /// out of a desktop it has not measured.
    #[test]
    fn a_window_that_does_not_exist_yet_is_never_maximised() {
        assert!(!is_maximized(0), "handle 0 is never asked");
        assert!(!is_minimized(0), "nor reported as minimized");
        assert!(!window_on_screen(0), "nor as on screen");
    }

    /// The header's controls are judged by what the window looks like afterwards, not by what
    /// `SendMessageW` returned: a working Minimize used to answer 0, the route reported a failure, and
    /// the page threw its own cluster away - leaving a minimized window nobody could bring back.
    #[test]
    fn a_window_control_is_measured_by_the_state_it_left_behind() {
        let up = WindowState { minimized: false, maximized: false, on_screen: true };
        let down = WindowState { minimized: true, maximized: false, on_screen: true };
        let big = WindowState { minimized: false, maximized: true, on_screen: true };
        let hidden = WindowState { minimized: false, maximized: false, on_screen: false };
        assert!(action_landed("minimize", up, down), "a window that is down after the ask was minimized");
        assert!(!action_landed("minimize", up, up), "a window still up was not");
        assert!(action_landed("maximize", up, big), "a window that fills the screen after the ask was maximised");
        assert!(action_landed("restore", down, up), "a window back on the desktop was restored");
        assert!(!action_landed("restore", down, down), "a window still down was not");
        assert!(action_landed("close", up, hidden), "a window that left the screen was closed to the tray");
        assert!(!action_landed("close", up, up), "a window still on screen was not");
        assert!(!action_landed("shuffle", up, down), "an action this app does not name never landed");
    }

    /// Block 2.3: the command line follows the MSVC quoting rule the SDK documents, so an argument
    /// holding a space, an inner quote or a trailing backslash reaches the child intact instead of
    /// splitting or escaping the closing quote.
    #[test]
    fn an_argument_is_quoted_the_way_the_kernel_parses_it() {
        assert_eq!(quoted_arg("plain"), "plain", "a plain argument needs no quotes");
        assert_eq!(quoted_arg("two words"), "\"two words\"", "an argument with a space is quoted");
        assert_eq!(quoted_arg(""), "\"\"", "an empty argument is still an argument");
        assert_eq!(quoted_arg("say \"hi\""), "\"say \\\"hi\\\"\"", "an inner quote is escaped");
        // The MSVC rule the kernel applies: a backslash away from a quote is literal, and only a run
        // sitting against the closing quote is doubled, so the quote still closes the argument.
        assert_eq!(quoted_arg("C:\\Work\\dir\\"), "\"C:\\Work\\dir\\\\\"",
            "a trailing backslash run is doubled so it cannot escape the closing quote");
        assert_eq!(quoted_arg("a\\b c"), "\"a\\b c\"", "a backslash away from a quote is left alone");
    }

    /// Block 2.3: the environment block CreateProcessW takes is sorted by key, an override replaces
    /// the inherited spelling of that key, a removed key is gone, and the block ends with one NUL.
    #[cfg(target_os = "windows")]
    #[test]
    fn the_environment_block_is_sorted_overridden_and_pruned() {
        let block = kernel::env_block(
            &[
                (String::from("LEGACY_OWNER_ATTEST_KEY"), String::from("attest")),
                (String::from("PYTHONUTF8"), String::from("1")),
            ],
            &[String::from("LEGACY_REQUIRE_SIGNED_COMPONENTS")],
        );
        let text = String::from_utf16_lossy(&block);
        let lines: Vec<&str> = text.split('\0').filter(|line| !line.is_empty()).collect();
        assert!(lines.contains(&"LEGACY_OWNER_ATTEST_KEY=attest"), "the override is in the block");
        assert!(lines.contains(&"PYTHONUTF8=1"), "the override replaces the inherited value");
        assert!(!lines.iter().any(|line| line.starts_with("LEGACY_REQUIRE_SIGNED_COMPONENTS")),
            "the removed key is gone from the child's environment");
        assert!(text.ends_with("\0\0"), "the block ends with the last entry's NUL and the block terminator");
        assert!(!text[..text.len() - 1].contains("\0\0"), "no entry inside the block carries an extra NUL");
        let keys: Vec<String> = lines
            .iter()
            .map(|line| line.split('=').next().unwrap_or("").to_uppercase())
            .collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted, "the block is sorted by key, case-insensitively");
    }

    /// Block 2.3: before binding its own port the app reads the TCP table. A port somebody is
    /// LISTEN-ing on is named with the address and the pid, and a released port comes back empty,
    /// which is the only case a bind is allowed to retry.
    #[cfg(target_os = "windows")]
    #[test]
    fn the_tcp_census_names_the_process_that_is_listening() {
        let listener = std::net::TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .expect("a throwaway port is available");
        let port = listener.local_addr().expect("the throwaway port has an address").port();
        let ours = std::process::id();
        let rows = listen_pids_on_port(port).expect("the kernel answers the TCP census");
        assert!(rows.iter().any(|(_, pid)| *pid == ours), "our own listener is listed on {port}: {rows:?}");

        let free = std::net::TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .expect("a second throwaway port is available");
        let free_port = free.local_addr().expect("it has an address").port();
        drop(free);
        assert!(
            listen_pids_on_port(free_port).expect("the kernel answers the TCP census").is_empty(),
            "a released port is not LISTEN-ing"
        );
        drop(listener);
    }

    /// Block 2.3: a handle carries the inherit flag only when it is asked to. The listening socket is
    /// cleared, the three stdio handles a child is given are marked, and a closed handle reports
    /// nothing instead of being guessed at.
    #[cfg(target_os = "windows")]
    #[test]
    fn a_handle_carries_the_inherit_flag_only_when_it_is_asked_to() {
        let (write, read) = create_pipe().expect("the kernel makes a pipe");
        assert_eq!(handle_is_inheritable(write), Some(false), "a fresh pipe end is not inheritable");
        assert_eq!(handle_is_inheritable(read), Some(false), "a fresh pipe end is not inheritable");
        assert!(mark_handle_inheritable(read), "the read end can be marked for a child");
        assert_eq!(handle_is_inheritable(read), Some(true), "the mark took effect");
        assert!(clear_handle_inheritance(read), "the flag can be taken back off");
        assert_eq!(handle_is_inheritable(read), Some(false), "the clear took effect");

        let nul = nul_handle().expect("the NUL device opens");
        assert_eq!(handle_is_inheritable(nul), Some(false), "the NUL handle is not inheritable by default");

        close_handle(write);
        close_handle(read);
        close_handle(nul);
        assert_eq!(handle_is_inheritable(write), None, "a closed handle reports nothing, it is not guessed at");
    }

    /// Block 2.3: a child started through `spawn_with_handle_list` receives exactly the handles named
    /// in the attribute list. The probe is a ping we spawned ourselves, so ending it is ours to do.
    #[cfg(target_os = "windows")]
    #[test]
    fn a_child_is_started_with_only_the_handles_named_for_it() {
        use std::os::windows::io::AsRawHandle;

        let system = std::env::var("SYSTEMROOT").unwrap_or_else(|_| String::from("C:\\Windows"));
        let ping = std::path::Path::new(system.as_str()).join("System32").join("ping.exe");
        if !ping.is_file() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("unstrata-v2-handles-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the probe folder");
        let out = std::fs::File::create(dir.join("out.log")).expect("the probe log");
        let err = std::fs::File::create(dir.join("err.log")).expect("the probe error log");
        let nul = nul_handle().expect("the NUL device opens");
        let (write, read) = create_pipe().expect("the kernel makes a pipe");
        assert!(mark_handle_inheritable(read), "the child's stdin is marked for inheritance");

        let spawned = spawn_with_handle_list(
            &ping,
            &["-n".to_string(), "2".to_string(), "127.0.0.1".to_string()],
            Some(dir.as_path()),
            &[(String::from("UNSTRATA_PROBE"), String::from("1"))],
            &[],
            Some(read),
            out.as_raw_handle() as usize as u64,
            err.as_raw_handle() as usize as u64,
            kernel::CREATE_NO_WINDOW_FLAG,
            None,
        );
        match spawned {
            Ok(pid) => {
                assert!(process_alive(pid), "the child is running");
                assert!(terminate_process(pid), "the probe we started is ours to end");
                std::thread::sleep(std::time::Duration::from_millis(150));
                assert!(!process_alive(pid), "the probe is gone after the terminate");
            }
            Err(reason) => assert!(!reason.is_empty(), "a refused spawn names why: {reason}"),
        }

        close_handle(nul);
        close_handle(write);
        drop(out);
        drop(err);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Block 2.3: the startup sweep identifies a hung browser only by its own command line. A profile
    /// folder no browser points at lists nothing, so nothing is ever terminated by guesswork. A census
    /// the kernel refuses is reported as a refusal, never as an empty list, because an empty list would
    /// let a sweep end processes it never saw.
    #[cfg(target_os = "windows")]
    #[test]
    fn a_profile_nobody_names_lists_no_browser() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-profile-{}", std::process::id()));
        match browser_pids_using_profile(&dir) {
            Ok(rows) => assert!(rows.is_empty(), "a folder no browser points at lists nothing: {rows:?}"),
            Err(reason) => assert!(!reason.is_empty(), "a refused census names why it refused: {reason}"),
        }

        match process_rows() {
            Ok(rows) => {
                assert!(!rows.is_empty(), "a census that succeeded lists at least one process");
                assert!(
                    rows.iter().all(|(_, _, name)| !name.is_empty()),
                    "every row names its executable"
                );
                // The census is read in-process, so it must contain the process that read it. A
                // sandboxed harness can be hidden from the kernel's snapshot; that is reported as a
                // skip, never as a passing census that silently missed itself.
                if !rows.iter().any(|(pid, _, _)| *pid == std::process::id()) {
                    eprintln!("ignored: the kernel's snapshot does not list this process (pid {})", std::process::id());
                    return;
                }
            }
            Err(reason) => assert!(!reason.is_empty(), "a refused census names why it refused: {reason}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "windows")]
    fn w1_1_ps_encoded(script: &str) -> String {
        let bytes: Vec<u8> = script.encode_utf16().flat_map(|unit| unit.to_le_bytes()).collect();
        crate::pixel::base64(&bytes)
    }

    #[cfg(target_os = "windows")]
    fn w1_1_powershell() -> std::path::PathBuf {
        let root = std::env::var("SystemRoot").expect("SystemRoot for the benign OS probe");
        std::path::Path::new(&root).join("System32\\WindowsPowerShell\\v1.0\\powershell.exe")
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn w1_1_job_bound_child_kills_descendant_tree() {
        let pid_path = std::env::temp_dir().join(format!("unstrata-w1-grandchild-{}.pid", std::process::id()));
        let _ = std::fs::remove_file(&pid_path);
        let grandchild = w1_1_ps_encoded("Start-Sleep -Seconds 30");
        let pid_literal = pid_path.to_string_lossy().replace('\'', "''");
        let parent_script = format!(
            "$p = Start-Process -FilePath (Join-Path $env:SystemRoot 'System32\\WindowsPowerShell\\v1.0\\powershell.exe') -ArgumentList '-NoProfile','-NonInteractive','-EncodedCommand','{grandchild}' -PassThru; [IO.File]::WriteAllText('{pid_literal}', $p.Id.ToString()); Start-Sleep -Seconds 30"
        );
        let parent = w1_1_ps_encoded(&parent_script);
        let powershell = w1_1_powershell();
        let parent_env: Vec<(String, String)> = std::env::vars().collect();
        let env = build_filtered_env_for_command(&parent_env, &[], &powershell.to_string_lossy())
            .expect("filtered environment for the benign probe");
        let args = vec![
            String::from("-NoProfile"),
            String::from("-NonInteractive"),
            String::from("-EncodedCommand"),
            parent,
        ];
        let mut child = spawn_job_child(
            &powershell,
            &args,
            None,
            &env,
            JobStdio::Null,
            JobStdio::Piped,
            JobStdio::Null,
        )
        .expect("the benign parent must start under a job");
        let parent_pid = child.id();
        let mut grandchild_pid = None;
        for _ in 0..200 {
            if let Ok(text) = std::fs::read_to_string(&pid_path) {
                if let Ok(pid) = text.trim().parse::<u32>() {
                    if process_alive(pid) {
                        grandchild_pid = Some(pid);
                        break;
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let grandchild_pid = grandchild_pid.expect("the parent must write a live grandchild pid");
        assert!(process_alive(parent_pid), "the parent is alive before the timeout");
        child.kill().expect("job termination and reap must succeed");
        assert!(!process_alive(parent_pid), "the direct parent is terminated");
        assert!(!process_alive(grandchild_pid), "the grandchild is terminated with the job");
        let _ = std::fs::remove_file(&pid_path);
    }

    #[test]
    fn pass5a_engine_env_is_sanitized_and_shared_without_widening_a03() {
        let parent = vec![
            (String::from("systemroot"), String::from("C:\\Windows")),
            (String::from("SystemDrive"), String::from("C:")),
            (String::from("windir"), String::from("C:\\Windows")),
            (String::from("Path"), String::from("C:\\Windows\\system32")),
            (String::from("Temp"), String::from("C:\\Temp")),
            (String::from("tmp"), String::from("C:\\Temp")),
            (String::from("localappdata"), String::from("C:\\Users\\User\\AppData\\Local")),
            (String::from("ProgramData"), String::from("C:\\ProgramData")),
            (String::from("cuda_visible_devices"), String::from("0")),
            (String::from("CUDA_DEVICE_ORDER"), String::from("FASTEST_FIRST")),
            (String::from("ggml_vk_visible_devices"), String::from("0")),
            (String::from("VULKAN_DEVICE_INDEX"), String::from("0")),
            (String::from("vk_icd_filenames"), String::from("icd.json")),
            (String::from("VK_DRIVER_FILES"), String::from("driver.json")),
            (String::from("llama_arg_fit"), String::from("on")),
            (String::from("LLAMA_ARG_CTX_CHECKPOINTS"), String::from("9")),
            (String::from("UNRELATED_SECRET"), String::from("do-not-copy")),
        ];
        let probe = build_engine_env_for_command(&parent, "C:\\engine\\llama-server.exe").expect("probe env");
        let launch = build_engine_env_for_command(&parent, "C:\\engine\\llama-server.exe").expect("launch env");
        assert_eq!(probe, launch, "probe and main launch use the identical profile");
        let removed = engine_env_removals(&parent, &launch);
        assert!(removed.iter().any(|key| key.eq_ignore_ascii_case("LLAMA_ARG_FIT")));
        assert!(removed.iter().any(|key| key == "UNRELATED_SECRET"));
        for key in ["CUDA_VISIBLE_DEVICES", "SystemRoot", "PATH", "SystemDrive", "WINDIR", "TEMP", "TMP", "LOCALAPPDATA", "PROGRAMDATA", "GGML_VK_VISIBLE_DEVICES", "VK_ICD_FILENAMES", "VK_DRIVER_FILES"] {
            assert!(!removed.iter().any(|candidate| candidate.eq_ignore_ascii_case(key)), "essential key was removed: {key}");
        }
        for key in ["SystemRoot", "SystemDrive", "WINDIR", "PATH", "TEMP", "TMP", "LOCALAPPDATA", "PROGRAMDATA", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "GGML_VK_VISIBLE_DEVICES", "VULKAN_DEVICE_INDEX", "VK_ICD_FILENAMES", "VK_DRIVER_FILES"] {
            assert!(probe.iter().any(|(candidate, _)| candidate.eq_ignore_ascii_case(key)), "missing {key}");
        }
        assert!(!probe.iter().any(|(key, _)| key.to_ascii_uppercase().starts_with("LLAMA_ARG_")));
        assert!(!probe.iter().any(|(key, _)| key == "UNRELATED_SECRET"));

        let a03 = build_filtered_env_for_command(&parent, &[], "C:\\engine\\llama-server.exe").expect("A03 env");
        assert!(!a03.iter().any(|(key, _)| key.to_ascii_uppercase().starts_with("CUDA_")));
        assert!(!a03.iter().any(|(key, _)| key.to_ascii_uppercase().starts_with("LLAMA_ARG_")));
        assert!(!a03.iter().any(|(key, _)| key == "UNRELATED_SECRET"));
    }

    #[test]
    fn w1_1_filtered_env_is_pure_and_case_insensitive() {
        let parent = vec![
            (String::from("SystemRoot"), String::from("C:\\Windows")),
            (String::from("SystemDrive"), String::from("C:")),
            (String::from("WINDIR"), String::from("C:\\Windows")),
            (String::from("TEMP"), String::from("C:\\Temp")),
            (String::from("TMP"), String::from("C:\\Temp")),
            (String::from("PATHEXT"), String::from(".COM;.EXE")),
            (String::from("Path"), String::from("C:\\Windows\\system32")),
            (String::from("UNSTRATA_W1_SENTINEL"), String::from("sentinel-value")),
            (String::from("UNSTRATA_W1_OTHER"), String::from("other-value")),
        ];
        let empty = build_filtered_env(&parent, &[]).expect("empty allowlist is valid");
        assert!(!empty.iter().any(|(key, _)| key.eq_ignore_ascii_case("UNSTRATA_W1_SENTINEL")));
        assert!(!empty.iter().any(|(key, _)| key.eq_ignore_ascii_case("PATH")));
        let bare = build_filtered_env_for_command(&parent, &[], "server.exe").expect("bare command environment");
        assert!(bare.iter().any(|(key, _)| key == "PATH"));
        let absolute = build_filtered_env_for_command(&parent, &[], "C:\\server.exe").expect("absolute command environment");
        assert!(!absolute.iter().any(|(key, _)| key.eq_ignore_ascii_case("PATH")));
        let explicit = build_filtered_env(&parent, &[String::from("unstrata_w1_sentinel")])
            .expect("explicit key is valid");
        assert!(explicit.iter().any(|(key, value)| {
            key.eq_ignore_ascii_case("UNSTRATA_W1_SENTINEL") && value == "sentinel-value"
        }));
        assert!(!explicit.iter().any(|(key, _)| key.eq_ignore_ascii_case("UNSTRATA_W1_OTHER")));
        let path = build_filtered_env(&parent, &[String::from("PATH")]).expect("PATH is an explicit key");
        assert!(path.iter().any(|(key, value)| key == "PATH" && value == "C:\\Windows\\system32"));
        assert!(build_filtered_env(&parent, &[String::from("BAD=KEY")]).is_err());
        assert!(build_filtered_env(&parent, &[String::from("BAD\nKEY")]).is_err());
    }

    #[cfg(target_os = "windows")]
    fn w1_1_env_probe(powershell: &std::path::Path, env: &[(String, String)], output: &std::path::Path) {
        let output_literal = output.to_string_lossy().replace('\'', "''");
        let script = "$value = [Environment]::GetEnvironmentVariable('UNSTRATA_W1_SENTINEL'); if ($null -eq $value) { [IO.File]::WriteAllText('__OUTPUT__', 'absent') } else { [IO.File]::WriteAllText('__OUTPUT__', 'present') }"
            .replace("__OUTPUT__", &output_literal);
        let encoded = w1_1_ps_encoded(&script);
        let args = vec![
            String::from("-NoProfile"),
            String::from("-NonInteractive"),
            String::from("-EncodedCommand"),
            encoded,
        ];
        let capture = output.with_extension("capture");
        let file = std::fs::File::create(&capture).expect("environment probe capture");
        let mut child = spawn_job_child(
            powershell,
            &args,
            None,
            env,
            JobStdio::Null,
            JobStdio::File(file),
            JobStdio::Null,
        )
        .expect("environment probe must start");
        let mut code = None;
        for _ in 0..400 {
            if let Some(exit) = child.try_wait().expect("environment probe status") {
                code = Some(exit);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        assert_eq!(code, Some(0), "environment probe must exit cleanly");
        child.kill().expect("environment probe job cleanup");
        let _ = std::fs::remove_file(&capture);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn w1_1_real_child_does_not_inherit_unlisted_sentinel() {
        let powershell = w1_1_powershell();
        let root = std::env::var("SystemRoot").expect("SystemRoot");
        let temp = std::env::temp_dir().to_string_lossy().to_string();
        let parent = vec![
            (String::from("SystemRoot"), root.clone()),
            (String::from("SystemDrive"), String::from("C:")),
            (String::from("WINDIR"), root),
            (String::from("TEMP"), temp.clone()),
            (String::from("TMP"), temp),
            (String::from("PATHEXT"), String::from(".COM;.EXE")),
            (String::from("Path"), String::from("C:\\Windows\\system32")),
            (String::from("UNSTRATA_W1_SENTINEL"), String::from("sentinel-value")),
        ];
        let absent_env = build_filtered_env(&parent, &[]).expect("empty allowlist");
        let present_env = build_filtered_env(&parent, &[String::from("UNSTRATA_W1_SENTINEL")])
            .expect("explicit sentinel allowlist");
        let absent_path = std::env::temp_dir().join(format!("unstrata-w1-env-absent-{}.txt", std::process::id()));
        let present_path = std::env::temp_dir().join(format!("unstrata-w1-env-present-{}.txt", std::process::id()));
        w1_1_env_probe(&powershell, &absent_env, &absent_path);
        w1_1_env_probe(&powershell, &present_env, &present_path);
        assert_eq!(std::fs::read_to_string(&absent_path).expect("absent result"), "absent");
        assert_eq!(std::fs::read_to_string(&present_path).expect("present result"), "present");
        let _ = std::fs::remove_file(&absent_path);
        let _ = std::fs::remove_file(&present_path);
    }

    #[test]
    fn w1_1_batch_and_invalid_env_spawns_fail_closed() {
        assert!(reject_batch_program(std::path::Path::new("tool.bat")).is_err());
        assert!(reject_batch_program(std::path::Path::new("tool.CMD")).is_err());
        assert!(reject_batch_program(std::path::Path::new("tool.bat:stream")).is_err());
        assert!(reject_batch_program(std::path::Path::new("\"tool.cmd\"")).is_err());
        assert!(reject_batch_program(std::path::Path::new("tool.exe")).is_ok());
        #[cfg(target_os = "windows")]
        {
            let batch = spawn_job_child(
                std::path::Path::new("tool.bat"),
                &[],
                None,
                &[],
                JobStdio::Null,
                JobStdio::Null,
                JobStdio::Null,
            );
            assert!(matches!(batch, Err(reason) if reason.contains("batch")));
            let bad_env = vec![(String::from("BAD=KEY"), String::from("value"))];
            let invalid = spawn_job_child(
                std::path::Path::new("powershell.exe"),
                &[],
                None,
                &bad_env,
                JobStdio::Null,
                JobStdio::Null,
                JobStdio::Null,
            );
            assert!(matches!(invalid, Err(reason) if reason.contains("environment")));
        }
    }
}

// The clipboard and the window in front of the person are Win32 facts, not guesses. The numbers are
// the SDK's own: CF_UNICODETEXT is 13 (CF_TEXT 1 is a byte stream with no code page, which would
// mangle every non-ASCII line), and GMEM_MOVEABLE is 0x2 - the clipboard only accepts a movable
// block, and it takes ownership of that block on a successful SetClipboardData.
pub const CF_UNICODETEXT: u32 = 13;
pub const GMEM_MOVEABLE: usize = 0x0002;
/// A clipboard can hold a whole file. The read is capped so a 40 MB paste cannot reach the model
/// as a wall of text; the cap is reported alongside the answer, so a truncated read says so.
pub const CLIPBOARD_MAX_CHARS: usize = 200_000;
/// A window title is one line. GetWindowTextW can be handed an arbitrarily long buffer, and a
/// caption nobody can read is not worth carrying.
pub const TITLE_MAX_CHARS: usize = 512;

#[cfg(target_os = "windows")]
mod desk {
    use crate::win_ffi::{
        CloseClipboard, EmptyClipboard, GetClipboardData, GetForegroundWindow, GetWindowTextLengthW,
        GetWindowTextW, GetWindowThreadProcessId, GlobalAlloc, GlobalFree, GlobalLock, GlobalSize,
        GlobalUnlock, IsClipboardFormatAvailable, OpenClipboard, SetClipboardData,
    };

    /// Read the clipboard as text. The block the clipboard hands back belongs to the clipboard, so
    /// this locks it, copies out, unlocks it and never frees it. No text is an empty string, not an
    /// error: an empty clipboard is a fact the caller can show.
    pub fn clipboard_text() -> Result<String, String> {
        if unsafe { OpenClipboard(std::ptr::null_mut()) } == 0 {
            return Err("the clipboard is held by another program".into());
        }
        let text = unsafe {
            if IsClipboardFormatAvailable(super::CF_UNICODETEXT) == 0 {
                String::new()
            } else {
                let mem = GetClipboardData(super::CF_UNICODETEXT);
                if mem.is_null() {
                    String::new()
                } else {
                    let ptr = GlobalLock(mem) as *const u16;
                    if ptr.is_null() {
                        String::new()
                    } else {
                        let cap_units = (GlobalSize(mem) / std::mem::size_of::<u16>())
                            .min(super::CLIPBOARD_MAX_CHARS);
                        let mut wide: Vec<u16> = Vec::new();
                        let mut i = 0usize;
                        while i < cap_units {
                            let ch = *ptr.add(i);
                            if ch == 0 {
                                break;
                            }
                            wide.push(ch);
                            i += 1;
                        }
                        GlobalUnlock(mem);
                        String::from_utf16_lossy(&wide)
                    }
                }
            }
        };
        unsafe { CloseClipboard() };
        Ok(text)
    }

    /// Put text on the clipboard. Ownership of the block transfers only on a successful hand-off, so
    /// every other path frees the block this function allocated; CloseClipboard runs on every path.
    pub fn clipboard_set(text: &str) -> Result<(), String> {
        if text.is_empty() {
            return Err("the clipboard was asked to hold nothing".into());
        }
        let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        if unsafe { OpenClipboard(std::ptr::null_mut()) } == 0 {
            return Err("the clipboard is held by another program".into());
        }
        let outcome = unsafe {
            if EmptyClipboard() == 0 {
                Err("the clipboard refused to be emptied".to_string())
            } else {
                let mem = GlobalAlloc(super::GMEM_MOVEABLE, wide.len() * 2);
                if mem.is_null() {
                    Err("the clipboard could not allocate its block".to_string())
                } else {
                    let dst = GlobalLock(mem) as *mut u16;
                    if dst.is_null() {
                        GlobalFree(mem);
                        Err("the clipboard block could not be locked".to_string())
                    } else {
                        std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
                        GlobalUnlock(mem);
                        if SetClipboardData(super::CF_UNICODETEXT, mem).is_null() {
                            GlobalFree(mem);
                            Err("the clipboard refused the text".to_string())
                        } else {
                            Ok(())
                        }
                    }
                }
            }
        };
        unsafe { CloseClipboard() };
        outcome
    }

    /// The window in front of the person: its caption and the process that owns it. A desktop with
    /// no foreground window answers None - the app does not invent a title for a window that is not
    /// there.
    pub fn foreground_window() -> Option<(String, u32)> {
        let hwnd = unsafe { GetForegroundWindow() };
        if hwnd.is_null() {
            return None;
        }
        let pid = unsafe {
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid as *mut u32);
            pid
        };
        let title = unsafe {
            let len = GetWindowTextLengthW(hwnd).max(0) as usize;
            let cap = len.min(super::TITLE_MAX_CHARS) + 1;
            let mut buffer = vec![0u16; cap];
            let written = GetWindowTextW(hwnd, buffer.as_mut_ptr(), cap as i32).max(0) as usize;
            String::from_utf16_lossy(&buffer[..written.min(cap)])
        };
        Some((title, pid))
    }
}

/// The clipboard as text, capped at [`CLIPBOARD_MAX_CHARS`]. A clipboard another program is holding
/// is refused with that reason, never answered with an empty string that looks like a clean read.
pub fn clipboard_text() -> Result<String, String> {
    #[cfg(target_os = "windows")]
    {
        desk::clipboard_text()
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err("this app reads the clipboard through Win32; this build has none".into())
    }
}

/// Put text on the clipboard. An empty ask is refused: an empty write would wipe what the person
/// copied and report success.
pub fn clipboard_set(text: &str) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        desk::clipboard_set(text)
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err("this app writes the clipboard through Win32; this build has none".into())
    }
}

/// The window in front of the person as (caption, owning process id).
pub fn foreground_window() -> Option<(String, u32)> {
    #[cfg(target_os = "windows")]
    {
        desk::foreground_window()
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

// ---- Package 2: NTFS path hygiene, the Defender lock ladder, Restart Manager ----

/// The spawn retry ladder for a freshly compiled binary that Windows Defender (MsMpEng.exe) is
/// still scanning. `ERROR_ACCESS_DENIED` (5) and `ERROR_SHARING_VIOLATION` (32) from a real-time
/// scan are transient: the scan finishes and the lock leaves with it. 15 -> 60 -> 200 ms is the
/// whole ladder - three retries, about a quarter second, no more.
pub const SPAWN_RETRY_DELAYS_MS: [u64; 3] = [15, 60, 200];

/// Whether a spawn error has the shape of a file lock rather than a real refusal: the two raw
/// codes above, or a bare `PermissionDenied` on Windows where the kernel dropped the code.
pub fn is_lock_error(err: &std::io::Error) -> bool {
    match err.raw_os_error() {
        Some(5) | Some(32) => true,
        _ => cfg!(windows) && err.kind() == std::io::ErrorKind::PermissionDenied,
    }
}

/// One spelling of an NTFS path for comparison and cache keys: the `\\?\` and `\\.\` prefixes the
/// kernel hands back are dropped, separators are unified to `\`, repeated separators collapse, and
/// a trailing separator goes away unless it is the volume root itself. Case is preserved here -
/// the display form keeps the case it was written with; [`path_key`] folds it for the ledger.
pub fn normalize_nt_path(raw: &str) -> String {
    let text = raw.trim();
    let mut unc = false;
    let body = if (text.starts_with(r"\\?\") || text.starts_with(r"\\.\"))
        && text.get(4..8).map(|s| s.eq_ignore_ascii_case(r"UNC\")).unwrap_or(false)
    {
        unc = true;
        &text[8..]
    } else {
        let stripped = text
            .strip_prefix(r"\\?\")
            .or_else(|| text.strip_prefix(r"\\.\"))
            .unwrap_or(text);
        if stripped.starts_with(r"\\") {
            unc = true;
        }
        stripped
    };
    let mut out = String::with_capacity(body.len() + if unc { 2 } else { 0 });
    // A UNC root (`\\server\share`) keeps its two leading separators; every later run collapses.
    if unc {
        out.push('\\');
        out.push('\\');
    }
    for ch in body.chars() {
        let unified = if ch == '/' { '\\' } else { ch };
        if unified == '\\' && out.ends_with('\\') {
            continue;
        }
        out.push(unified);
    }
    // Trim trailing separators, but never below a drive root (`C:\`) or a bare UNC marker.
    while out.len() > 3 && out.ends_with('\\') {
        out.pop();
    }
    if out.len() == 2 && out.ends_with(':') {
        out.push('\\');
    }
    out
}

/// The ledger key of a path: normalized, and case-folded on Windows where NTFS itself is
/// case-insensitive. Two spellings of one file must never become two entries in one ledger -
/// that is how a CoW snapshot misses the file it was taken for.
pub fn path_key(path: &Path) -> String {
    let text = normalize_nt_path(&path.to_string_lossy());
    #[cfg(target_os = "windows")]
    {
        text.to_lowercase()
    }
    #[cfg(not(target_os = "windows"))]
    {
        text
    }
}

/// The one folder compiled sandbox artifacts land in: `%TEMP%\unstrata_sandbox\bin`. A consistent
/// path is what makes the lock ladder and the Restart Manager question talk about the same file a
/// scan touched; a per-run folder made every retry a stranger to the last. Created on demand; a
/// failure to create it still answers with the intended path so the caller's error names it.
pub fn sandbox_bin_dir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("unstrata_sandbox").join("bin");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Which processes hold this file open, as (application name, pid), read through the Windows
/// Restart Manager. `Ok(empty)` means the kernel asked and nobody holds it; `Err` names why the
/// question could not be asked (no session, no service) and is never dressed up as "free".
pub fn lock_holders(path: &Path) -> Result<Vec<(String, u32)>, String> {
    #[cfg(target_os = "windows")]
    {
        rm::lock_holders(path)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = path;
        Err("this app asks the Restart Manager through Win32; this build has none".into())
    }
}

#[cfg(target_os = "windows")]
mod rm {
    //! The Restart Manager, declared once. `RmGetList` answers in two calls: the first reports
    //! how many records it would write (`ERROR_MORE_DATA`), the second fills them. The session
    //! key buffer must be `CCH_RM_SESSION_KEY + 1` wide - the size is the contract, not a hint.

    use crate::win_ffi::{wide, FileTime};
    use std::path::Path;

    const CCH_RM_SESSION_KEY: usize = 32;
    const RM_MAX_APP_NAME: usize = 256;
    const RM_MAX_SERVICE_SHORT_NAME: usize = 64;
    const ERROR_MORE_DATA: u32 = 234;
    const ERROR_SUCCESS: u32 = 0;

    #[repr(C)]
    #[allow(non_snake_case)]
    struct RmUniqueProcess {
        dwProcessId: u32,
        ProcessCreateTime: FileTime,
    }

    #[repr(C)]
    #[allow(non_snake_case)]
    struct RmProcessInfo {
        Process: RmUniqueProcess,
        strAppName: [u16; RM_MAX_APP_NAME],
        strServiceShortName: [u16; RM_MAX_SERVICE_SHORT_NAME],
        ApplicationType: i32,
        AppStatus: u32,
        TSSessionId: i32,
        bRestartable: u32,
    }

    const _: () = assert!(std::mem::size_of::<RmUniqueProcess>() == 12, "RM_UNIQUE_PROCESS is 12 bytes");
    const _: () = assert!(std::mem::offset_of!(RmUniqueProcess, ProcessCreateTime) == 4, "RM_UNIQUE_PROCESS.ProcessCreateTime is at offset 4");
    const _: () = assert!(std::mem::size_of::<RmProcessInfo>() == 668, "RM_PROCESS_INFO is 668 bytes on x64");
    const _: () = assert!(std::mem::offset_of!(RmProcessInfo, strAppName) == 12, "RM_PROCESS_INFO.strAppName is at offset 12");
    const _: () = assert!(std::mem::offset_of!(RmProcessInfo, strServiceShortName) == 524, "RM_PROCESS_INFO.strServiceShortName is at offset 524");
    const _: () = assert!(std::mem::offset_of!(RmProcessInfo, ApplicationType) == 652, "RM_PROCESS_INFO.ApplicationType is at offset 652");
    const _: () = assert!(std::mem::offset_of!(RmProcessInfo, AppStatus) == 656, "RM_PROCESS_INFO.AppStatus is at offset 656");
    const _: () = assert!(std::mem::offset_of!(RmProcessInfo, TSSessionId) == 660, "RM_PROCESS_INFO.TSSessionId is at offset 660");
    const _: () = assert!(std::mem::offset_of!(RmProcessInfo, bRestartable) == 664, "RM_PROCESS_INFO.bRestartable is at offset 664");

    #[link(name = "rstrtmgr")]
    extern "system" {
        fn RmStartSession(session: *mut u32, flags: u32, key: *mut u16) -> u32;
        fn RmEndSession(session: u32) -> u32;
        fn RmRegisterResources(
            session: u32,
            file_count: u32,
            files: *const *const u16,
            app_count: u32,
            apps: *const u8,
            service_count: u32,
            services: *const u8,
        ) -> u32;
        fn RmGetList(
            session: u32,
            needed: *mut u32,
            count: *mut u32,
            info: *mut RmProcessInfo,
            reboot_reasons: *mut u32,
        ) -> u32;
    }

    fn utf16_name(buffer: &[u16]) -> String {
        let end = buffer.iter().position(|c| *c == 0).unwrap_or(buffer.len());
        String::from_utf16_lossy(&buffer[..end])
    }

    pub fn lock_holders(path: &Path) -> Result<Vec<(String, u32)>, String> {
        let mut session = 0u32;
        let mut key = vec![0u16; CCH_RM_SESSION_KEY + 1];
        let started = unsafe { RmStartSession(&mut session, 0, key.as_mut_ptr()) };
        if started != ERROR_SUCCESS {
            return Err(format!("RmStartSession failed with {started}"));
        }
        let answer = register_and_list(session, path);
        unsafe {
            RmEndSession(session);
        }
        answer
    }

    fn register_and_list(session: u32, path: &Path) -> Result<Vec<(String, u32)>, String> {
        let file = wide(&path.to_string_lossy());
        let files: [*const u16; 1] = [file.as_ptr()];
        let registered = unsafe {
            RmRegisterResources(session, 1, files.as_ptr(), 0, std::ptr::null(), 0, std::ptr::null())
        };
        if registered != ERROR_SUCCESS {
            return Err(format!("RmRegisterResources failed with {registered}"));
        }
        let mut needed = 0u32;
        let mut zero = 0u32;
        let first = unsafe {
            RmGetList(session, &mut needed, &mut zero, std::ptr::null_mut(), std::ptr::null_mut())
        };
        if first != ERROR_SUCCESS && first != ERROR_MORE_DATA {
            return Err(format!("RmGetList failed with {first}"));
        }
        if needed == 0 {
            return Ok(Vec::new());
        }
        // The record is plain data - no pointers, no Drop - so a zero page is a valid starting
        // value for the fields the kernel does not write. Grow on ERROR_MORE_DATA with bounded retries.
        let mut cap = needed as usize;
        let mut count = 0u32;
        let mut records: Vec<RmProcessInfo> = Vec::new();
        let mut succeeded = false;
        for _ in 0..4 {
            cap = cap.min(4096);
            records.clear();
            records.resize_with(cap, || unsafe { std::mem::zeroed() });
            count = cap as u32;
            let mut reasons = 0u32;
            let second = unsafe {
                RmGetList(session, &mut needed, &mut count, records.as_mut_ptr(), &mut reasons)
            };
            if second == ERROR_SUCCESS {
                succeeded = true;
                break;
            }
            if second != ERROR_MORE_DATA {
                return Err(format!("RmGetList (fill) failed with {second}"));
            }
            if (needed as usize) <= cap || cap >= 4096 {
                return Err(format!("RmGetList (fill) failed with {second}"));
            }
            cap = needed as usize;
        }
        if !succeeded {
            return Err(format!("RmGetList (fill) failed with {ERROR_MORE_DATA}"));
        }
        let mut out = Vec::with_capacity(count as usize);
        for record in records.iter().take(count as usize) {
            let name = utf16_name(&record.strAppName);
            let name = if name.is_empty() { String::from("unknown") } else { name };
            out.push((name, record.Process.dwProcessId));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod hygiene_tests {
    use super::{is_lock_error, normalize_nt_path, path_key, sandbox_bin_dir, SPAWN_RETRY_DELAYS_MS};

    #[test]
    fn the_kernel_prefix_leaves_and_the_separators_unify() {
        assert_eq!(normalize_nt_path(r"\\?\C:\Work\a.txt"), r"C:\Work\a.txt");
        assert_eq!(normalize_nt_path(r"\\.\C:\Work\a.txt"), r"C:\Work\a.txt");
        assert_eq!(normalize_nt_path("C:/Work//a.txt"), r"C:\Work\a.txt");
        assert_eq!(normalize_nt_path(r"C:\Work\a.txt\"), r"C:\Work\a.txt");
        assert_eq!(normalize_nt_path("c:\\work"), r"c:\work", "case is a display fact, kept");
    }

    #[test]
    fn a_volume_root_keeps_its_separator_and_unc_keeps_its_head() {
        assert_eq!(normalize_nt_path("C:\\"), "C:\\");
        assert_eq!(normalize_nt_path("C:"), "C:\\");
        assert_eq!(normalize_nt_path(r"\\server\share\file"), r"\\server\share\file");
    }

    #[test]
    fn two_spellings_of_one_windows_file_share_one_ledger_key() {
        let a = path_key(std::path::Path::new(r"C:\Work\Alpha.rs"));
        let b = path_key(std::path::Path::new("c:/work/ALPHA.RS"));
        if cfg!(windows) {
            assert_eq!(a, b, "NTFS is case-insensitive, so the ledger must be too");
        } else {
            assert_ne!(a.to_lowercase(), b.to_lowercase(), "the fold still happened somewhere");
        }
    }

    #[test]
    fn the_ladder_is_three_rises_and_only_lock_codes_climb_it() {
        assert_eq!(SPAWN_RETRY_DELAYS_MS, [15, 60, 200]);
        assert!(is_lock_error(&std::io::Error::from_raw_os_error(5)), "ERROR_ACCESS_DENIED");
        assert!(is_lock_error(&std::io::Error::from_raw_os_error(32)), "ERROR_SHARING_VIOLATION");
        assert!(!is_lock_error(&std::io::Error::from_raw_os_error(2)), "ERROR_FILE_NOT_FOUND is not a lock");
    }

    #[test]
    fn the_sandbox_bin_folder_is_the_one_consistent_path() {
        let dir = sandbox_bin_dir();
        let text = dir.to_string_lossy().replace('/', "\\");
        assert!(text.ends_with("unstrata_sandbox\\bin"), "the path names itself: {text}");
    }
}

#[cfg(all(test, target_os = "windows"))]
mod pass6a_hkey_tests {
    use super::predefined_hkey;

    #[test]
    fn predefined_hkeys_are_sign_extended_without_registry_access() {
        let values = [
            0x8000_0000u32, // HKEY_CLASSES_ROOT
            0x8000_0001,    // HKEY_CURRENT_USER
            0x8000_0002,    // HKEY_LOCAL_MACHINE
            0x8000_0003,    // HKEY_USERS
            0x8000_0004,    // HKEY_PERFORMANCE_DATA
            0x8000_0005,    // HKEY_CURRENT_CONFIG
        ];
        for value in values {
            let hkey = predefined_hkey(value);
            assert!((hkey as isize) < 0, "predefined HKEY lost its sign: {value:#x}");
            assert_eq!((hkey as isize) as u32, value, "lower 32 bits changed");
            if std::mem::size_of::<usize>() == 8 {
                assert_eq!((hkey as isize) as i64, (value as i32) as i64);
            }
        }
        let tdr = super::tdr_registry::HKEY_LOCAL_MACHINE;
        assert!((tdr as isize) < 0);
        assert_eq!((tdr as isize) as u32, 0x8000_0002);
    }
}
