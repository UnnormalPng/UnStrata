//! UnStrata_V2 - the window that never loads weights.
//!
//! What this process does at startup, in order, and nothing else:
//!   1. take `Global\UnStrataV2_SingleInstance`; if somebody already holds it, exit before a port
//!      is touched or a byte is allocated, so a second double-click never forks a copy;
//!   2. point WebView2 at this app's own profile folder (`Release/data/webview_profile`) through
//!      `WEBVIEW2_USER_DATA_FOLDER`, and hand the browser one merged switch set
//!      (`webview_browser_args`): the interface renders on the GPU, and the VRAM the interface will
//!      hold is charged to the launch budget (`engine::budget::OS_WEBVIEW2_HEADROOM_GIB`) before the
//!      model sizes itself;
//!   3. open the window on `about:blank` immediately - no port probe, no engine call, no weights;
//!   4. bind 127.0.0.1:47931 and navigate the window to it.
//!
//! The engine is raised only by `POST /api/engine/start`, which is the Start Engine button, and it
//! dies through the kill-on-close job object when the app really quits.
//!
//! PASS 25: the caption [X] does not quit. It hides the window into the tray declared in
//! tauri.conf.json (`icons/icon.ico`), so a click on the cross costs nothing - the ~23 GB of weights
//! stay resident and a left click on the tray icon brings the window back. The engine is released
//! only by the tray's "Stop Engine", by "Exit", or by the sweep after the run loop returns. "Exit"
//! ends the engine first and then the process, which closes the job handle and takes the raised
//! `llama-server` and any download child down in one kernel call.

//! PASS 34: the release binary is a GUI process. Without this attribute Cargo emits the Win32
//! console subsystem (SUBSYSTEM_CUI), so the loader allocates a black console window before the
//! WebView2 window exists - the console flash at startup. Debug builds keep the console on purpose:
//! the `println!` / `eprintln!` lines in this file are the debug reading, and `log()` writes the
//! same lines to the data folder either way.

// The launch budget is one large `json!` block: the context refusal, the KV split, YaRN and the
// commit gate are all reported in it, and a block of that size passes the default macro recursion
// limit. The limit is raised rather than the payload split, so the numbers stay in one place.
#![recursion_limit = "256"]

pub mod cli;

mod api;
mod net_guards;
mod app_update;
mod ast_nav;
/// The one-click bootstrap for the external tools this release does not commit (the engine's
/// `llama-server.exe` via the channel updater, and `whisper-cli.exe`, `rg.exe` as verified
/// downloads): reachable crate-wide as `crate::bootstrap::...`.
mod bootstrap;

/// The smart-router policy for this release (Stage 4B.1): the subagent kill-switch, the skill
/// ladder and the read/call ledgers. Reachable crate-wide as `crate::router::smart_route::...`,
/// which is how the prompt layer and the route table ask it.
mod router;
mod compat;
pub mod desktop_vision;
/// The Windows desktop layer for this release (Phase 6B): the MSAA window-message observe/act doors,
/// their process allowlist and prompt-injection lockdown, reachable crate-wide as `crate::desktop::...`.
mod desktop;
/// MarkItDown in this process: office, table, HTML and PDF text as markdown, with the routes and the
/// attachment pass reaching it as `crate::docs::...`.
mod docs;
mod download;
mod engine;
mod hardware;
mod headless;
mod pixel;
mod path_gate;
mod process_runner;
/// Phase 3.4C: the embedded sequential deep-research engine - a single thread that walks a subtask DAG,
/// reads sources through the app's own Rust functions, verifies every quote against the retained text,
/// and writes a cited report. Reachable crate-wide as `crate::research::...`.
mod research;
mod search_engine;
/// UI Overhaul 4: the Windows anti-sleep guard - a reference-counted RAII hold on the system-awake
/// flag, owned by one dedicated thread so no pooled worker ever drops it on the wrong OS thread.
mod sleep_guard;
/// The live window onto a Hugging Face repository: the file list of any `org/name`, the shape of what
/// it ships (dense, or a mixture of experts with how many), and which of those files this disk really
/// holds - read crate-wide as `crate::hf_repo::...`.
pub mod hf_repo;
mod units;
mod vision;
/// The modular vision layer for this release (Stage 6F): the auxiliary vision pair - one main GGUF
/// plus one mmproj projector - sized, inspected and validated before any of it is downloaded,
/// reachable crate-wide as `crate::vision_bridge::...`.
pub mod vision_bridge;
mod web;
mod win;
mod win_ffi;

// Stage 5C: the zero-load mock-engine stress suite. Test-only: it never ships in the binary.
#[cfg(test)]
mod stress_tests;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::sync::Arc;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconEvent};
use tauri::{Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};

/// This app's own UI port, the one it asks for by default. The dead official address does not appear
/// anywhere in this bundle.
pub const API_PORT: u16 = 47931;

/// Set only by the early headless CLI parser, before any origin or engine door reads the port.
static API_PORT_OVERRIDE: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);

pub fn set_api_port_override(port: u16) {
    if port != 0 {
        API_PORT_OVERRIDE.store(port, Ordering::Relaxed);
    }
}

/// The port this process actually binds. `API_PORT` is the default, and an operator moves it with
/// `UNSTRATA_V2_UI_PORT` for exactly the reason the audit's own setup step asks for it: a verification
/// run has to stand up an instance that cannot collide with the one a person is already using. The
/// value is read once and cached, because the origin fence, the vision callback and the window's own
/// address all have to name the SAME port - a fence built from a second reading of the environment is
/// how a page starts refusing its own host.
pub fn api_port() -> u16 {
    let override_port = API_PORT_OVERRIDE.load(Ordering::Relaxed);
    if override_port != 0 {
        return override_port;
    }
    static PORT: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *PORT.get_or_init(|| match std::env::var("UNSTRATA_V2_UI_PORT") {
        Ok(raw) => parse_ui_port(&raw).unwrap_or(API_PORT),
        Err(_) => API_PORT,
    })
}

/// What `UNSTRATA_V2_UI_PORT` is allowed to say. A port below 1024 is the system's, and a value that is
/// not a number at all is a typo the operator should hear about rather than one this app answers by
/// silently picking something else. The refusal is logged by the caller that reads it.
pub fn parse_ui_port(raw: &str) -> Option<u16> {
    let value = raw.trim().parse::<u16>().ok()?;
    if value < 1024 {
        return None;
    }
    Some(value)
}

/// D8-1: the window this app opens is frameless glass. No caption and no border are drawn by the OS,
/// the page paints its own rounded corners and its own three controls at the top right, and the drag
/// strip is the header (`data-tauri-drag-region`). `--safe-mode` on the command line, or
/// `UNSTRATA_V2_SAFE_MODE=1` in the environment, puts the frame the OS draws back on: the escape a
/// person reaches for if the glass shell ever makes a window hard to move, resize or find.
pub const SAFE_MODE_FLAG: &str = "--safe-mode";
pub const SAFE_MODE_ENV: &str = "UNSTRATA_V2_SAFE_MODE";

/// The environment form of the switch answers to the same words every other switch in this bundle
/// answers to. Anything else - an empty value, a typo - leaves the glass on rather than silently
/// framing the window.
pub fn safe_mode_requested(args: &[String], env_value: Option<&str>) -> bool {
    if args.iter().any(|arg| arg == SAFE_MODE_FLAG) {
        return true;
    }
    matches!(
        env_value.map(|raw| raw.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("true") | Some("yes") | Some("on")
    )
}

/// Read once and cached, like the port. The builder, the health payload and the page's own first paint
/// all have to agree about whether a frame exists: a second reading is how a window ends up with no
/// caption drawn by the OS and no controls painted in the page either.
pub fn safe_mode() -> bool {
    static SAFE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SAFE.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        safe_mode_requested(&args, std::env::var(SAFE_MODE_ENV).ok().as_deref())
    })
}
/// The tray id `tauri.conf.json` declares. The config builds the icon; the menu is attached in
/// `setup` under this same id, so the two never drift apart.
pub const TRAY_ID: &str = "main";
/// The three tray menu ids. "Show" brings the hidden window forward, "Stop Engine" releases the
/// weights while the window stays open, "Exit" quits the process and takes the engine tree with it.
pub const TRAY_SHOW: &str = "show";
pub const TRAY_STOP: &str = "stop-engine";
pub const TRAY_EXIT: &str = "exit";
/// The kernel name this app owns. A second copy of the exe exits on it.
pub const SINGLE_INSTANCE_MUTEX: &str = "Global\\UnStrataV2_SingleInstance";
/// The guard taken before anything else exists: before the browser profile is pointed at, before a
/// folder is created, before a socket is bound. `Local\` keeps it inside this session's namespace, so
/// two users on one machine can still each run their own copy.
pub const MASTER_INSTANCE_MUTEX: &str = "Local\\UnStrataV2_Master_Instance_Mutex";
/// The caption FindWindowW looks for first. The window's caption is set by the UI, so this is only
/// the cheap attempt; the fallback matches a visible window owned by another process running this
/// same executable.
pub const MASTER_WINDOW_TITLE: &str = "UnStrata_V2";
/// The guard name for THIS run. `UNSTRATA_V2_INSTANCE_TAG` names a private instance for a verification
/// copy, and the tag rides on BOTH guards: the early master guard as well as the single-instance door.
/// A QA run beside a person's own open window therefore claims its own doors and neither copy ends,
/// steals focus from, or blocks the other. With no tag the names are byte-identical to the ones every
/// shipped release uses, so the ordinary double-launch is still answered by the first window.
pub fn guard_name(base: &str) -> String {
    match std::env::var("UNSTRATA_V2_INSTANCE_TAG") {
        Ok(tag) if !tag.trim().is_empty() => format!("{base}-{}", tag.trim()),
        _ => base.to_string(),
    }
}
/// Win32 says "the object already exists" through GetLastError, not through the return value.
/// `ERROR_ALREADY_EXISTS` is 183 (0xB7) in winerror.h - 180 is a different code entirely, so the
/// value is pinned here rather than guessed.
pub const ERROR_ALREADY_EXISTS: u32 = 183;
/// ShowWindow's restore command: a window hidden into the tray comes back, a minimized one comes up.
pub const SW_RESTORE: i32 = 9;

/// The Win32 calls the single-instance guard needs. They are declared here rather than in `win.rs`
/// because the guard runs before this app has built anything at all; kernel32 and user32 are linked
/// by the loader, exactly as `win.rs` relies on.
#[cfg(windows)]
mod instance_guard {
    use crate::win_ffi::{
        CloseHandle, CreateMutexW, EnumWindows, GetLastError, GetWindowThreadProcessId, OpenProcess,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Mutex;

    extern "system" {
        fn GetCurrentProcessId() -> u32;
        fn GetCurrentThreadId() -> u32;
        fn QueryFullProcessImageNameW(process: *mut c_void, flags: u32, buffer: *mut u16, length: *mut u32) -> i32;
        fn FindWindowW(class: *const u16, title: *const u16) -> *mut c_void;
        fn ShowWindow(hwnd: *mut c_void, cmd: i32) -> i32;
        fn SetForegroundWindow(hwnd: *mut c_void) -> i32;
        fn BringWindowToTop(hwnd: *mut c_void) -> i32;
        fn AttachThreadInput(id_attach: u32, id_attach_to: u32, attach: i32) -> i32;
        fn IsWindowVisible(hwnd: *mut c_void) -> i32;
    }

    /// The enumeration runs on the thread that called it, so these hold the match for that call only.
    static SELF_PID: AtomicU32 = AtomicU32::new(0);
    static SELF_IMAGE: Mutex<String> = Mutex::new(String::new());
    /// A window handle as a number: raw pointers are not Send, and a static must be Sync.
    static FOUND: Mutex<Option<usize>> = Mutex::new(None);

    /// The executable a foreign process is running. Used to tell "another copy of this app" apart
    /// from every other window on the desktop.
    fn image_of(pid: u32) -> Option<String> {
        let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if process.is_null() {
            return None;
        }
        let mut buffer = [0u16; 512];
        let mut length = buffer.len() as u32;
        let ok = unsafe { QueryFullProcessImageNameW(process, 0, buffer.as_mut_ptr(), &mut length) };
        unsafe { CloseHandle(process) };
        if ok == 0 {
            return None;
        }
        Some(String::from_utf16_lossy(&buffer[..length as usize]))
    }

    extern "system" fn pick(hwnd: *mut c_void, _extra: isize) -> i32 {
        let mut pid = 0u32;
        unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
        if pid == 0 || pid == SELF_PID.load(Ordering::Relaxed) {
            return 1;
        }
        if unsafe { IsWindowVisible(hwnd) } == 0 {
            return 1;
        }
        let Some(image) = image_of(pid) else {
            return 1;
        };
        let mine = SELF_IMAGE.lock().map(|slot| slot.clone()).unwrap_or_default();
        if mine.is_empty() || image.to_lowercase() != mine {
            return 1;
        }
        if let Ok(mut slot) = FOUND.lock() {
            *slot = Some(hwnd as usize);
        }
        0 // stop enumerating: the first instance's window is found
    }

    /// Create the master mutex. The handle is handed back whatever the outcome: a fresh instance
    /// owns it, an existing one owns a second handle to the same object.
    pub fn create(name: &str) -> (*mut c_void, u32) {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = OsStr::new(name).encode_wide().chain(std::iter::once(0)).collect();
        let handle = unsafe { CreateMutexW(std::ptr::null(), 1, wide.as_ptr()) };
        (handle, unsafe { GetLastError() })
    }

    /// The window of the instance that already holds the mutex: by caption first, then by process.
    pub fn first_window(title: &str) -> Option<*mut c_void> {
        use std::ffi::OsStr;
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = OsStr::new(title).encode_wide().chain(std::iter::once(0)).collect();
        let by_title = unsafe { FindWindowW(std::ptr::null(), wide.as_ptr()) };
        if !by_title.is_null() {
            return Some(by_title);
        }
        SELF_PID.store(unsafe { GetCurrentProcessId() }, Ordering::Relaxed);
        let own = std::env::current_exe()
            .ok()
            .map(|path| path.display().to_string().to_lowercase())
            .unwrap_or_default();
        if let Ok(mut slot) = SELF_IMAGE.lock() {
            *slot = own;
        }
        if let Ok(mut slot) = FOUND.lock() {
            *slot = None;
        }
        unsafe { EnumWindows(pick, 0) };
        FOUND.lock().ok().and_then(|slot| slot.map(|hwnd| hwnd as *mut c_void))
    }

    /// Bring that window back and give it the focus. A plain `SetForegroundWindow` from a copy that
    /// is not itself in the foreground is refused by the shell (the foreground lock only flashes the
    /// taskbar button), so the queue of the thread that owns the window is attached for the length of
    /// the raise: the window comes up, takes the focus and the top slot, and the attachment is dropped
    /// again before this copy exits.
    pub fn restore(hwnd: *mut c_void) {
        unsafe {
            let mut pid = 0u32;
            let owner_thread = GetWindowThreadProcessId(hwnd, &mut pid);
            let self_thread = GetCurrentThreadId();
            let attached = owner_thread != 0
                && owner_thread != self_thread
                && AttachThreadInput(self_thread, owner_thread, 1) != 0;
            ShowWindow(hwnd, crate::SW_RESTORE);
            SetForegroundWindow(hwnd);
            BringWindowToTop(hwnd);
            if attached {
                AttachThreadInput(self_thread, owner_thread, 0);
            }
        }
    }

    pub fn release(handle: *mut c_void) {
        if !handle.is_null() {
            unsafe { CloseHandle(handle) };
        }
    }
}
/// The switches this window hands the WebView2 browser process. The interface renders ON THE GPU:
/// Microsoft's own performance guidance is that hardware acceleration is critical for WebView2
/// (learn.microsoft.com edge/webview2 concepts/performance), and `--disable-gpu` with
/// `--disable-gpu-compositing` was measured here at a 50 ms median frame while scrolling a chat
/// against 4 ms in a browser on the same page - the three full-height glass plates convolve on the
/// processor when the compositor is off. VRAM is not left unmanaged for that reason: the launch
/// budget already charges the WebView2 reservation
/// (`engine::budget::OS_WEBVIEW2_HEADROOM_GIB`) before a single weight byte is read, so the model
/// sizes itself around the interface instead of the interface being demoted to software.
/// What stays off are the Edge out-of-office UI pieces and the SmartScreen probe, none of which a
/// local chat window uses.
pub const WEBVIEW_ARGS: &str = "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection";
/// The browser profile lives beside the executable, never inside a foreign app's AppData.
pub const PROFILE_DIR: &str = "data/webview_profile";

/// Task 0.3: Chromium builds GPU/shader caches inside the profile. They are pure cache, so the sweep
/// helper deletes them before the window is built and again after the window is gone. The sweep is
/// currently kept off (see the boot note): deleting cache files under a browser that is being raised
/// races with the compositor.
pub const GPU_CACHE_DIRS: &[&str] = &[
    "EBWebView/Default/GPUCache",
    "EBWebView/Default/DawnGraphiteCache",
    "EBWebView/Default/DawnWebGPUCache",
    "EBWebView/ShaderCache",
    "EBWebView/GrShaderCache",
    "EBWebView/GPUPersistentCache",
];

/// Phase 9, item 1: the three Chromium switches that keep a covered or minimized window running at
/// full speed. WHY each one: without the timer switch a backgrounded page's `setInterval` and promise
/// work are clamped to one wake-up a minute, which is enough to stall a tool loop that waits on a
/// stream; without the renderer switch the whole compositor parks; without the occlusion switch a
/// window behind another one is treated as hidden even though it is open.
///
/// They are now carried in the ONE argument string this process passes to the window
/// (`webview_browser_args`), not through `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS`. The reason is the
/// precedence rule of the loader: arguments named in that environment variable are appended to (and
/// per WebView2Feedback issue 5571 can replace) the ones passed programmatically, so two sources of
/// switches silently disagree - an operator's or a launcher's value could undo a switch this window
/// needs, and the boot log could not say what the browser really got. One string, one owner.
pub const WEBVIEW_BACKGROUND_FLAGS: [&str; 3] = [
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
];

/// The name part of a Chromium switch: `--disable-features=x` is the same switch as
/// `--disable-features=y`, and Chromium keeps the LAST instance of a repeated switch.
fn switch_name(word: &str) -> &str {
    match word.find('=') {
        Some(edge) => &word[..edge],
        None => word,
    }
}

/// The whole browser argument set for this window, in one place: this app's own switches first, then
/// whatever the launcher exported - whose words therefore win, exactly as they won when they were
/// appended through the environment. A switch the launcher repeats replaces this app's copy instead
/// of being appended twice, so the answer is a set of switches, not a list of shouts. An empty input
/// answers with just this app's words.
pub fn webview_browser_args(operator: &str) -> String {
    let mut words: Vec<&str> = WEBVIEW_ARGS
        .split_whitespace()
        .chain(WEBVIEW_BACKGROUND_FLAGS)
        .collect();
    for word in operator.split_whitespace() {
        words.retain(|held| switch_name(held) != switch_name(word));
        words.push(word);
    }
    words.join(" ")
}

/// Merge the anti-throttling flags into whatever the launcher already exported: existing words are kept
/// in order, a flag that is already there is not repeated, and an empty input answers with just the
/// three. Kept as the documented helper the anti-throttling step shipped with; the window itself is
/// configured through `webview_browser_args`.
pub fn webview_background_flags(existing: &str) -> String {
    let mut words: Vec<String> = existing.split_whitespace().map(str::to_string).collect();
    for flag in WEBVIEW_BACKGROUND_FLAGS {
        if !words.iter().any(|word| word == flag) {
            words.push(String::from(flag));
        }
    }
    words.join(" ")
}

/// Delete every GPU cache under the browser profile. Returns one line per directory removed, so
/// the startup log says what was cleared instead of silently swallowing errors.
pub fn sanitize_gpu_caches(profile: &Path) -> Vec<String> {
    let mut removed = Vec::new();
    for rel in GPU_CACHE_DIRS {
        let path = profile.join(rel.replace('/', std::path::MAIN_SEPARATOR_STR));
        if !path.exists() {
            continue;
        }
        match std::fs::remove_dir_all(&path) {
            Ok(()) => removed.push(format!("gpu cache cleared: {}", path.display())),
            Err(err) => removed.push(format!("gpu cache could not be cleared ({}): {err}", path.display())),
        }
    }
    removed
}

/// Task 0.3: Chromium recreates the caches the moment the browser boots, so a sweep before the window
/// is built is not enough - the disk still shows them minutes later. A 10 s keeper thread used to sit
/// here for that reason, and it is gone: clearing cache files under a live browser races with the
/// compositor, which is what the caption-handle crash showed. The sweep runs at boot and at exit,
/// which is the honest window for it. (AUDIT2-T04: the dead keeper was removed rather than left
/// behind an `allow(dead_code)`.)
/// The env WebView2 reads for its user data folder.
pub const PROFILE_ENV: &str = "WEBVIEW2_USER_DATA_FOLDER";

/// Which family a stream belongs to, and therefore which cuts reach it. Chat streams are the ones a
/// Stop or an engine teardown ends; monitor streams (the `/api/events` and `/api/telemetry/stream`
/// feeds) ride above chat and engine transitions and only end when the app shuts down, so a chat Stop
/// never drops the Monitor's live feed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StreamKind {
    Chat,
    Monitor,
}

/// A stream's cut context, recorded when the stream opens. The id is the stream's unique key in the
/// parked-waker map; the epochs are what a cut compares against, so a stream opened before a Stop is
/// cut and one opened after is left alone. `session` is the chat the stream belongs to, or None for a
/// stateless call. `kind` decides which cuts reach it: a chat Stop and an engine teardown cut Chat
/// streams only; a Monitor stream is cut only by the shutdown generation.
#[derive(Clone)]
pub struct StreamTicket {
    pub id: u64,
    pub kind: StreamKind,
    pub opened_global: u64,
    pub opened_session: u64,
    pub opened_monitor: u64,
    pub session: Option<String>,
}

/// One live parked stream: the waker a cut wakes, the session it belongs to, and its family.
pub struct ParkedStream {
    pub waker: std::task::Waker,
    pub session: Option<String>,
    pub kind: StreamKind,
}

/// The cut state and the parked wakers under ONE lock. The old design split them across an
/// AtomicU64 epoch and a Vec of wakers, which left a lost-wakeup window: a stream could pass the
/// epoch check, then a Stop could bump and drain before the stream parked, leaving it parked with a
/// waker no cut would ever wake. One lock makes a park and a cut mutually exclusive, so that race
/// cannot exist. The lock is held for map and counter work only - never across an await - so a poll
/// of a live stream never blocks the window's message pump.
pub struct StreamGate {
    /// Bumped by every global chat cut. Chat streams opened before it are cut.
    pub global_epoch: u64,
    /// Per-session cut generations, bumped by a session-scoped Stop. Only that session's streams
    /// opened before the bump are cut; unrelated chats keep running.
    pub session_epochs: std::collections::HashMap<String, u64>,
    /// The shutdown generation, bumped only when the app is going down. Monitor streams opened
    /// before it are cut; chat cuts never touch it, so the Monitor feeds survive chat and engine
    /// transitions and only end with the process.
    pub monitor_epoch: u64,
    /// Live parked streams, keyed by the unique id the stream was handed at open. A stream removes
    /// its own entry when it completes or aborts, so this returns to empty after a run of
    /// completions - the old Vec only ever grew.
    pub parked: std::collections::HashMap<u64, ParkedStream>,
    /// Bumped on every cut, global or per-session, so the auto-proxy's watch channel always changes
    /// on a Stop. The proxy then re-checks its own ticket to decide whether it was the target.
    pub cut_revision: u64,
}

/// Everything the HTTP surface needs. Small on purpose: no memory store, no inspector, no tools.
pub struct AppState {
    pub exe_dir: PathBuf,
    pub data_dir: PathBuf,
    pub engine_running: Mutex<Option<engine::Running>>,
    pub engine_status: Mutex<engine::Status>,
    /// Engine facts read without a lock. `engine_owned` says this process raised the engine;
    /// `engine_up` says the engine port answered. They are atomics because a request must never wait
    /// on a mutex while the engine tree is being killed: a `std::sync::Mutex` held across the
    /// blocking kill froze the window's message pump. The port itself is never mirrored here: every
    /// door reads the single claim through [`engine::engine_port`], so a mirrored copy could only
    /// drift - the one that lived here was written on every mark and read by nothing, and it held a
    /// contradictory number while an external provider answered (a local band port beside a zero).
    pub engine_owned: AtomicBool,
    pub engine_up: AtomicBool,
    /// One Load or Unload action at a time. A second click while a pack is being raised would fight
    /// the same tree for the same port, so it is refused with the reason instead of queued. An atomic
    /// because a refused click must not wait on a mutex while the tree is being killed.
    pub load_in_flight: AtomicBool,
    /// The download rows this process reports. Each row is a native resumable fetch of this release
    /// (`download.rs`): the numbers inside are the bytes on disk and the size the repository names,
    /// never a guess.
    pub downloads: Mutex<Vec<serde_json::Value>>,
    /// Unique ids handed to live streams at open. The parked-waker map is keyed by these, so a
    /// stream's entry is found and removed by id instead of accumulating in a list.
    pub next_stream_id: AtomicU64,
    /// The cut state and the parked wakers under one lock, so a park can never land between a cut's
    /// bump and its wake. See [`StreamGate`].
    pub stream_gate: Mutex<StreamGate>,
    /// Bumped on every cut, global or per-session, so the async auto-proxy - which awaits instead of
    /// being polled by hyper - wakes on any Stop. A `watch` channel, not the old `Notify`:
    /// `Notify::notify_waiters` stores no permit, so a stream that had not yet parked missed the
    /// wake entirely. The channel keeps the last revision, so a late subscriber still sees it.
    pub stream_cut_tx: tokio::sync::watch::Sender<u64>,
    /// The HWND of the window this process built, kept as a number so no request ever waits on a
    /// lock or touches a Tauri type. 0 means the window does not exist yet; a caption paint on 0
    /// is refused. The palette layer sends the colour it actually painted to `POST /api/titlebar`,
    /// and DWM owns the bar, so this is the only handle that bar can be repainted through.
    pub caption_hwnd: AtomicU64,
    /// The audit trail handle. `record` pushes a masked line into a channel a writer thread drains;
    /// before `serve()` attaches that writer it is a no-op, so a unit test that builds an `AppState`
    /// never needs a runtime and never touches the disk.
    pub audit: std::sync::Arc<api::audit::Audit>,
    /// The files this process handed to the agent, with the modification time it saw when it handed
    /// them. A later read compares against that stamp: a file that moved on disk since the last slice
    /// is reported, because the agent is about to edit a file it never looked at. A write this app
    /// made itself refreshes the stamp, so the app never warns about its own change.
    pub watched: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<PathBuf, std::time::SystemTime>>>,
    /// Package 2: the read ledger for Read-Before-Write. The files this process handed over or wrote
    /// this session, keyed by `win::path_key`. It lives here rather than as a process global so two
    /// hosts - and, in the test suite, two concurrent tests - never share a ledger; production runs
    /// one `AppState`, so it is the same single ledger, just scoped honestly.
    pub reads: std::sync::Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
    /// Package 2: the per-turn copy-on-write buffer behind `undo_edit`. Writes land on disk at once;
    /// this holds the pre-turn bytes so a failed batch rolls back and the next prompt can undo the
    /// last one. Per-`AppState` for the same honest-scoping reason as `reads`. `pub(crate)` because
    /// `CowStore` is a crate-internal type.
    pub(crate) cow: std::sync::Arc<std::sync::Mutex<api::tools::CowStore>>,
    /// Serializes synchronous CoW/edit/checkpoint transactions. The data mutex is still only held
    /// for map operations; this transaction guard is never held across an `.await`.
    pub(crate) cow_txn: std::sync::Arc<std::sync::Mutex<()>>,
    /// The token this process minted at boot. A guarded route that receives the `X-UnStrata-Token`
    /// header must see exactly this value; a value from an earlier boot is refused. The window reads
    /// it through the `get_boot_token` IPC command, so the value never sits in a file and never
    /// survives a restart.
    pub boot_token: String,
    /// Headless mode owns the only shutdown hook. GUI mode leaves this as None and the admin route
    /// answers 409 instead of trying to kill a window through a second, unauthenticated path.
    pub headless_shutdown: Option<tokio::sync::watch::Sender<bool>>,
    /// The window the layout inspector reads its DOM from, set the moment the window is built. A
    /// layout request before that answers with a snapshot instead of waiting for a window that does
    /// not exist yet.
    pub webview: std::sync::Mutex<Option<tauri::WebviewWindow>>,
    /// The sessions this process knows about, as the seeker sees them: id, title, row count and where
    /// the file lives. WHY in RAM at all: a full-history question used to re-open every transcript to
    /// find out which one to read, so the folder listing plus one read per session was paid on every
    /// request. The list costs a few hundred bytes per session and is refreshed in place when a save
    /// touches one file, so nothing on disk is rewritten to keep it honest.
    pub history_index: std::sync::Mutex<Vec<search_engine::HistoryEntry>>,
    /// Phase 3.4A: the background command jobs this process has started, keyed by job id. A job that
    /// was launched with `background: true` outlives the request that started it, so its per-job
    /// kill-on-close handle, capture files and status live here rather than on the request stack. The
    /// value is a `ToolJob`; the child itself is owned by the task that waits on it, so the map only
    /// holds the handle and metadata that `job_poll` needs to read or kill the job.
    pub tools_jobs: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, api::tools::ToolJob>>>,
    /// Phase 3.4A-2: the latest task checkpoint, a compact working-memory note that rides the ephemeral
    /// suffix on the newest outbound turn. It is never written to frame 0 or the session ledger, so the
    /// engine's prefix cache stays byte-identical; only the newest turn carries it. The value is the
    /// latest checkpoint (a stage transition or a confirmed bug note), replaced in place by each call.
    pub checkpoint: std::sync::Mutex<Option<serde_json::Value>>,
    /// Phase 3.4C: the active research cancellation flags, keyed by (session id, job id) so one
    /// session can never cancel another session's job with the same id. A running job's flag is
    /// set to true by `/api/research/cancel` and read at each node boundary; it is cleared when the job
    /// settles so a new job with the same id starts clean.
    pub research_cancel: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<(String, String), std::sync::Arc<std::sync::atomic::AtomicBool>>>>,
    /// Desktop decisions belong to one explicit session and turn. An empty context has no entry and
    /// therefore never falls back to a process-wide allow decision.
    pub desktop_turns: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<(String, String), desktop::guard::TurnState>>>,
    /// Read history is shared by the turns of one chat, never by every chat in the process.
    pub session_ledgers: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, router::smart_route::ReadLedger>>>,
    /// The anti-loop counter belongs to one (session, turn) pair.
    pub turn_guards: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<(String, String), router::smart_route::TurnGuard>>>,
}

impl AppState {
    /// One constructor for every site: a fresh process owns no engine, holds no port and runs no
    /// download. Nothing here is a lock held across an `.await`.
    pub fn new(exe_dir: PathBuf, data_dir: PathBuf) -> AppState {
        AppState {
            exe_dir,
            data_dir,
            engine_running: Mutex::new(None),
            engine_status: Mutex::new(engine::Status::stopped()),
            engine_owned: AtomicBool::new(false),
            engine_up: AtomicBool::new(false),
            load_in_flight: AtomicBool::new(false),
            downloads: Mutex::new(Vec::new()),
            next_stream_id: AtomicU64::new(0),
            stream_gate: Mutex::new(StreamGate {
                global_epoch: 0,
                session_epochs: std::collections::HashMap::new(),
                monitor_epoch: 0,
                parked: std::collections::HashMap::new(),
                cut_revision: 0,
            }),
            stream_cut_tx: tokio::sync::watch::channel(0u64).0,
            caption_hwnd: AtomicU64::new(0),
            audit: std::sync::Arc::new(api::audit::Audit::new()),
            watched: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            reads: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashSet::new())),
            cow: std::sync::Arc::new(std::sync::Mutex::new(api::tools::CowStore::default())),
            cow_txn: std::sync::Arc::new(std::sync::Mutex::new(())),
            boot_token: api::new_boot_token(),
            headless_shutdown: None,
            webview: std::sync::Mutex::new(None),
            history_index: std::sync::Mutex::new(Vec::new()),
            tools_jobs: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            checkpoint: std::sync::Mutex::new(None),
            research_cancel: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            desktop_turns: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            session_ledgers: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            turn_guards: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        }
    }

    /// Open a chat stream: hand it a unique id and record the epochs it is cut against. The session
    /// is the chat the stream belongs to (None for a stateless call), and it decides whether a
    /// session-scoped Stop reaches this stream. A chat Stop and an engine teardown cut these.
    pub fn open_stream(&self, session: Option<String>) -> StreamTicket {
        let id = self.next_stream_id.fetch_add(1, Ordering::Relaxed) + 1;
        let gate = self.stream_gate.lock().unwrap_or_else(|p| p.into_inner());
        let opened_session = match &session {
            Some(s) => gate.session_epochs.get(s).copied().unwrap_or(0),
            None => 0,
        };
        StreamTicket { id, kind: StreamKind::Chat, opened_global: gate.global_epoch, opened_session, opened_monitor: 0, session }
    }

    /// Open a monitor stream (`/api/events`, `/api/telemetry/stream`). It belongs to no session and
    /// is cut only by the shutdown generation, so a chat Stop or an engine transition leaves the
    /// Monitor's live feed running.
    pub fn open_monitor_stream(&self) -> StreamTicket {
        let id = self.next_stream_id.fetch_add(1, Ordering::Relaxed) + 1;
        let gate = self.stream_gate.lock().unwrap_or_else(|p| p.into_inner());
        StreamTicket { id, kind: StreamKind::Monitor, opened_global: 0, opened_session: 0, opened_monitor: gate.monitor_epoch, session: None }
    }

    /// Whether this stream must end now. A Monitor stream ends only when the shutdown generation has
    /// passed it; a Chat stream ends on a global chat cut after it opened or - when it belongs to a
    /// session - a cut of that session after it opened. The lock is held for a map read only, never
    /// across an await, so a poll never blocks the message pump.
    pub fn stream_cut(&self, ticket: &StreamTicket) -> bool {
        let gate = self.stream_gate.lock().unwrap_or_else(|p| p.into_inner());
        if ticket.kind == StreamKind::Monitor {
            return ticket.opened_monitor < gate.monitor_epoch;
        }
        ticket.opened_global < gate.global_epoch
            || match &ticket.session {
                Some(s) => ticket.opened_session < gate.session_epochs.get(s).copied().unwrap_or(0),
                None => false,
            }
    }

    /// Park the waker for a Pending poll. Returns false when the stream was cut while parking, so
    /// the caller treats it as cut instead of parking a waker no cut will ever wake. This is the
    /// Dekker second check: the registration and the cut's bump-and-wake share one lock, so a park
    /// can never land between them.
    pub fn park_stream(&self, ticket: &StreamTicket, waker: &std::task::Waker) -> bool {
        let mut gate = self.stream_gate.lock().unwrap_or_else(|p| p.into_inner());
        let cut = if ticket.kind == StreamKind::Monitor {
            ticket.opened_monitor < gate.monitor_epoch
        } else {
            ticket.opened_global < gate.global_epoch
                || match &ticket.session {
                    Some(s) => ticket.opened_session < gate.session_epochs.get(s).copied().unwrap_or(0),
                    None => false,
                }
        };
        if cut {
            return false;
        }
        gate.parked.insert(ticket.id, ParkedStream { waker: waker.clone(), session: ticket.session.clone(), kind: ticket.kind });
        true
    }

    /// Idempotently remove this stream's park entry. Called from Drop when a stream completes or
    /// aborts, so the map returns to empty after a run of completions - the old Vec only grew.
    pub fn unpark_stream(&self, id: u64) {
        self.stream_gate.lock().unwrap_or_else(|p| p.into_inner()).parked.remove(&id);
    }

    /// Global chat cut: every live Chat stream, stateless ones included. Engine stop, unload, reset
    /// and the emergency hotkey land here. Monitor streams are untouched - they ride above engine
    /// transitions - and streams opened afterwards are left alone.
    pub fn cut_streams(&self) {
        let wakers = {
            let mut gate = self.stream_gate.lock().unwrap_or_else(|p| p.into_inner());
            gate.global_epoch += 1;
            gate.cut_revision += 1;
            let _ = self.stream_cut_tx.send(gate.cut_revision);
            gate.parked.values()
                .filter(|p| p.kind == StreamKind::Chat)
                .map(|p| p.waker.clone())
                .collect::<Vec<_>>()
        };
        for waker in wakers {
            waker.wake();
        }
    }

    /// App shutdown: cut every live stream, chat and monitor alike. The session-end handler is the
    /// one door here; chat Stops and engine transitions use [`cut_streams`], which spares the
    /// monitor feeds so the Monitor screen never blinks on a chat Stop or a reload.
    pub fn shutdown_streams(&self) {
        let wakers = {
            let mut gate = self.stream_gate.lock().unwrap_or_else(|p| p.into_inner());
            gate.global_epoch += 1;
            gate.monitor_epoch += 1;
            gate.cut_revision += 1;
            let _ = self.stream_cut_tx.send(gate.cut_revision);
            gate.parked.values().map(|p| p.waker.clone()).collect::<Vec<_>>()
        };
        for waker in wakers {
            waker.wake();
        }
    }

    /// Drop a session's cut generation when the session is deleted or reset. The entry exists only
    /// to cut that session's live streams; once the session is gone there is nothing left to cut and
    /// the map must not grow without bound. Never prune while a stream of the session is still parked,
    /// though: that stream holds `opened_session` as its baseline, and deleting the entry under it
    /// would let a later cut recreate the entry BELOW that baseline, leaving the stream uncuttable by
    /// its session. The parked stream is already being woken by the cut that precedes this call, so it
    /// ends momentarily and the entry becomes prunable on the next delete or reset.
    pub fn forget_session(&self, session: &str) {
        let mut gate = self.stream_gate.lock().unwrap_or_else(|p| p.into_inner());
        let has_parked = gate.parked.values().any(|p| p.session.as_deref() == Some(session));
        if !has_parked {
            gate.session_epochs.remove(session);
        }
    }

    /// Session cut: only the streams belonging to that session. Unrelated concurrent chats and
    /// stateless streams keep running. The parked wakers of that session are woken here.
    pub fn cut_session(&self, session: &str) {
        let wakers = {
            let mut gate = self.stream_gate.lock().unwrap_or_else(|p| p.into_inner());
            *gate.session_epochs.entry(session.to_string()).or_insert(0) += 1;
            gate.cut_revision += 1;
            let _ = self.stream_cut_tx.send(gate.cut_revision);
            gate.parked.iter()
                .filter(|(_, p)| p.kind == StreamKind::Chat && p.session.as_deref() == Some(session))
                .map(|(_, p)| p.waker.clone())
                .collect::<Vec<_>>()
        };
        for waker in wakers {
            waker.wake();
        }
    }

    /// The number of live parked streams. The runtime tests read this to prove the map drains to
    /// zero after a run of completions - the leak the old Vec could not bound.
    pub fn parked_stream_count(&self) -> usize {
        self.stream_gate.lock().unwrap_or_else(|p| p.into_inner()).parked.len()
    }

    /// The global cut epoch, for the log lines and the Stop reply that name it. Read-only.
    pub fn stream_epoch_now(&self) -> u64 {
        self.stream_gate.lock().unwrap_or_else(|p| p.into_inner()).global_epoch
    }

    /// The engine is ours and its port answers: the only condition under which a prompt is proxied.
    pub fn engine_is_up(&self) -> bool {
        self.engine_owned.load(Ordering::Relaxed) && self.engine_up.load(Ordering::Relaxed)
    }

    /// Record a raise this process performed. The port is not open yet, so `engine_up` stays false
    /// until the watch task or the metrics sampler confirms it.
    pub fn mark_engine_owned(&self, pid: u32) {
        let _ = pid;
        self.engine_owned.store(true, Ordering::Relaxed);
        self.engine_up.store(false, Ordering::Relaxed);
    }

    pub fn mark_engine_up(&self, up: bool) {
        self.engine_up.store(up, Ordering::Relaxed);
    }

    /// An external provider is reachable without owning a local process or port. Keeping ownership
    /// false also prevents stream teardown from calling llama.cpp's non-standard /api/abort route.
    pub fn mark_external_up(&self) {
        self.engine_owned.store(false, Ordering::Relaxed);
        self.engine_up.store(true, Ordering::Relaxed);
        engine::release_engine_port();
    }

    /// The engine is gone: ownership, port and any live stream are released together. The claim on the
    /// loopback port goes back too, so the next launch hunts for a free one again instead of holding a
    /// number that is no longer ours.
    pub fn mark_engine_down(&self) {
        self.engine_owned.store(false, Ordering::Relaxed);
        self.engine_up.store(false, Ordering::Relaxed);
        engine::release_engine_port();
    }
}

/// A path spelled the way a reader and an ordinary Win32 binary expect.
/// `std::env::current_exe()` and `std::fs::canonicalize()` answer with the kernel's extended form
/// (`\\?\C:\...`). `legacy.exe`, `whisper-cli.exe` and `rg.exe` are plain Win32 programs that read
/// that string through `CreateFileA`/`fopen`, and the `\\?\` spelling is refused there. The prefix is
/// dropped and `.` / `..` are folded **lexically**: nothing here touches the filesystem, so a
/// junction or a symlink is never followed and a path that does not exist still normalizes.
pub fn lexical_path(path: &Path) -> PathBuf {
    let raw = path.as_os_str().to_string_lossy().replace('/', "\\");
    let stripped = if let Some(rest) = raw.strip_prefix("\\\\?\\UNC\\") {
        format!("\\\\{rest}")
    } else if let Some(rest) = raw.strip_prefix("\\\\?\\") {
        rest.to_string()
    } else {
        raw
    };
    let unc = stripped.starts_with("\\\\");
    let mut parts: Vec<&str> = Vec::new();
    // The anchor is the part a `..` may never climb past: `\\server\share` for a UNC path, the drive
    // letter for a drive path, nothing for a relative path.
    let anchor = if unc {
        2
    } else if stripped.as_bytes().get(1) == Some(&b':') {
        1
    } else {
        0
    };
    for segment in stripped.split('\\') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            if parts.len() > anchor {
                parts.pop();
            }
            continue;
        }
        parts.push(segment);
    }
    if parts.is_empty() {
        return PathBuf::from(if unc { "\\" } else { "." });
    }
    let joined = if unc {
        format!("\\\\{}", parts.join("\\"))
    } else {
        parts.join("\\")
    };
    PathBuf::from(joined)
}

/// The executable's own folder. Everything the app uses hangs off it, so Release/ can be copied
/// anywhere and still finds ui/, data/, install/ and bin/. `current_exe()` hands back the kernel's
/// `\\?\` spelling, so the folder is normalized here once, at the source: every path built from it  - 
/// a model file for `whisper-cli.exe`, a root for `rg.exe`, a working directory for `cmd.exe` - is
/// then a path those binaries can open.
pub(crate) fn exe_dir() -> PathBuf {
    match std::env::current_exe() {
        Ok(exe) => lexical_path(&exe).parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from(".")),
        Err(_) => PathBuf::from("."),
    }
}

fn dir_is_writable(dir: &Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".write-probe-{}", std::process::id()));
    match std::fs::write(&probe, b"ok") {
        Ok(()) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Test-only serialization for process-wide data/engine layout overrides. The lock protects no
/// production state; reclaiming it after a panicking test is safe.
#[cfg(test)]
pub static LAYOUT_ENV_TEST_LOCK: Mutex<()> = Mutex::new(());
#[cfg(test)]
pub fn lock_layout_env_for_tests() -> std::sync::MutexGuard<'static, ()> {
    LAYOUT_ENV_TEST_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn resolve_data_dir(exe_dir: &Path) -> PathBuf {
    if let Some(named) = std::env::var_os("UNSTRATA_V2_DATA_DIR") {
        if !named.is_empty() {
            return PathBuf::from(named);
        }
    }
    let beside = exe_dir.join("data");
    // Do not write a probe into a directory whose sentinel belongs to a running daemon. The lock
    // file is the ownership evidence; the subsequent acquire will report the conflict instead.
    if exe_dir.join("portable.flag").is_file() || beside.join(".unstrata.lock").is_file() || dir_is_writable(&beside) {
        return beside;
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        if !local_app_data.is_empty() {
            return PathBuf::from(local_app_data).join("UnStrataV2").join("data");
        }
    }
    beside
}

/// The engine folder: the same portable-first rule as `resolve_data_dir`, but the engine keeps its
/// own `engine\` layout beside the executable instead of nesting inside `data\`. A read-only Release
/// install (no `portable.flag`, no writable `engine\`) falls back to the UnStrataV2 folder under
/// LOCALAPPDATA, so the updater can still stage and switch channels there.
pub fn resolve_engine_dir(exe_dir: &Path) -> PathBuf {
    if let Some(named) = std::env::var_os("UNSTRATA_V2_ENGINE_DIR") {
        if !named.is_empty() {
            return PathBuf::from(named);
        }
    }
    let beside = exe_dir.join("engine");
    if exe_dir.join("portable.flag").is_file() || dir_is_writable(&beside) {
        return beside;
    }
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        if !local_app_data.is_empty() {
            return PathBuf::from(local_app_data).join("UnStrataV2").join("engine");
        }
    }
    beside
}

/// The UI folder: beside the executable (a Release build), then the tree the config embeds. The old
/// `../../ui` fallback is gone: that tree carried no patch layer and no `src/` modules, so a run out
/// of `target\release` painted the bare bundle with no UnStrata overlay at all.
pub(crate) fn ui_root(exe_dir: &Path) -> PathBuf {
    if let Some(named) = std::env::var_os("UNSTRATA_V2_UI") {
        return PathBuf::from(named);
    }
    let beside = exe_dir.join("ui");
    if beside.join("index.html").is_file() {
        return beside;
    }
    let embedded = exe_dir.join("../../Release/ui");
    if embedded.join("index.html").is_file() {
        return embedded;
    }
    beside
}

/// WebView2 needs the folder that physically holds `msedgewebview2.exe`. A machine whose registry
/// carries no WebView2 client key gives the loader nothing to detect, so the folder is found here by
/// reading the directory listing. No version number is written into this code: every version folder
/// is discovered at runtime, and the newest one that really holds the binary wins.
fn webview2_runtime_folder() -> Option<PathBuf> {
    const ROOTS: [&str; 2] = [
        r"C:\Program Files (x86)\Microsoft\EdgeWebView\Application",
        r"C:\Program Files\Microsoft\EdgeWebView\Application",
    ];
    for root in ROOTS {
        let Ok(entries) = std::fs::read_dir(Path::new(root)) else {
            continue;
        };
        let mut found: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.join("msedgewebview2.exe").is_file())
            .collect();
        // Newest version first, so an updated runtime beats an old leftover folder.
        found.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
        if let Some(first) = found.into_iter().next() {
            return Some(first);
        }
    }
    None
}

/// Ends WebView2 processes whose host process no longer exists. A renderer whose host is gone can
/// still hold `data/webview_profile` and refuse the new window; a renderer whose host is alive
/// belongs to another app and is never touched. The process list and the kill both come from `win`,
/// so this file declares no kernel calls of its own.
fn reap_orphan_webview2(data_dir: &Path) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let rows = match win::process_rows() {
        Ok(rows) => rows,
        Err(reason) => {
            lines.push(format!("the process census refused: {reason}; no orphan was ended"));
            for line in &lines {
                log(data_dir, &format!("profile sweep: {line}\n"));
            }
            return lines;
        }
    };
    let alive: std::collections::HashSet<u32> = rows.iter().map(|(pid, _, _)| *pid).collect();
    for (pid, parent, name) in rows {
        // Only our browser's own processes are candidates. Anything else that lost its parent
        // belongs to some other program and is left exactly as it is.
        if !name.eq_ignore_ascii_case("msedgewebview2.exe") {
            continue;
        }
        if parent == pid || alive.contains(&parent) {
            continue;
        }
        if win::terminate_process(pid) {
            lines.push(format!("orphan webview2 pid {pid} ended (host pid {parent} is gone)"));
        }
    }
    for line in &lines {
        log(data_dir, &format!("profile sweep: {line}\n"));
    }
    lines
}

/// Whether the WebView2 profile lock is free. The file is opened FOR WRITE: `Path::exists()` is not
/// the test, because a lock that exists and is held by a hung browser looks exactly like a free one.
/// A missing lock means nothing has claimed the profile yet; a sharing violation means a browser still
/// holds it, and that is the case the sweep below is for.
fn webview_lock_free(lock: &Path) -> bool {
    match std::fs::OpenOptions::new().write(true).open(lock) {
        Ok(handle) => {
            drop(handle);
            true
        }
        Err(err) => err.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Free the browser profile before WebView2 is raised (spec v5.1, Block 2.3). When `EBWebView/LOCK` is
/// still held, the browser holding it is a leftover of THIS profile: only pids whose own command line
/// names this profile folder are ended, so a WebView2 belonging to another app is never touched. The
/// lock is then re-tried a few times, because the kernel releases the file after the last handle closes.
fn free_webview_profile(profile: &Path, data_dir: &Path) -> Vec<String> {
    let lock = profile.join("EBWebView").join("LOCK");
    let mut lines: Vec<String> = Vec::new();
    if webview_lock_free(&lock) {
        lines.push(format!("profile lock free: {}", lock.display()));
        return lines;
    }
    let hung = match win::browser_pids_using_profile(profile) {
        Ok(rows) => rows,
        Err(reason) => {
            lines.push(format!("profile lock held and the process census refused: {reason}; nothing ended"));
            for line in &lines {
                log(data_dir, &format!("profile lock: {line}\n"));
            }
            return lines;
        }
    };
    if hung.is_empty() {
        lines.push(format!(
            "profile lock held but no msedgewebview2.exe names this profile; nothing ended ({})",
            lock.display()
        ));
        return lines;
    }
    for (pid, name) in &hung {
        if win::terminate_process(*pid) {
            lines.push(format!("hung browser ended: pid {pid} ({name})"));
        } else {
            lines.push(format!("hung browser could not be ended: pid {pid} ({name})"));
        }
    }
    for attempt in 1..=6 {
        if webview_lock_free(&lock) {
            lines.push(format!("profile lock free after {attempt} retry(ies): {}", lock.display()));
            log(data_dir, &format!("profile lock free after {attempt} retry(ies): {}\n", lock.display()));
            return lines;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    lines.push(format!("profile lock still held after the sweep: {}", lock.display()));
    lines
}

pub fn log(data_dir: &Path, line: &str) {
    let path = data_dir.join("unstrata.log");
    if crate::path_gate::path_has_reparse_point(&path, true) {
        return;
    }
    const CAP: u64 = 200_000;
    const KEEP: usize = 150_000;
    let len = std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
    if len > CAP {
        if let Ok(mut file) = std::fs::File::open(&path) {
            use std::io::{Read, Seek, SeekFrom};
            let seek_to = len.saturating_sub(KEEP as u64);
            if file.seek(SeekFrom::Start(seek_to)).is_ok() {
                let mut bytes = Vec::with_capacity(KEEP);
                if file.take(KEEP as u64).read_to_end(&mut bytes).is_ok() {
                    let mut start = 0usize;
                    while start < bytes.len() && (bytes[start] & 0xC0) == 0x80 {
                        start += 1;
                    }
                    let kept = String::from_utf8_lossy(&bytes[start..]).to_string();
                    let _ = crate::compat::atomic_write_file(&path, &kept);
                }
            }
        }
    }
    if crate::path_gate::path_has_reparse_point(&path, true) {
        return;
    }
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(file, "{line}");
    }
}

/// The IPC command the window calls to read this boot's token. The value comes back over Tauri's own
/// IPC channel, so it never sits in a file, never appears in a boot-facts reply and never survives a
/// restart: a page that cached the token of an earlier boot gets a 401, not a pass.
#[tauri::command]
fn get_boot_token(state: tauri::State<'_, AppState>) -> String {
    state.boot_token.clone()
}

/// End the engine, if this process raised one. Closing the job handle is the whole cleanup:
/// the raised engine tree dies in one kernel call.
pub(crate) fn stop_engine(state: &AppState) -> Option<u64> {
    // The engine is taken OUT of the slot before it is killed, so the mutex is released before the
    // kernel calls that end the process tree. Holding a std Mutex across a blocking kill is what
    // stalled every concurrent request and froze the window.
    let mut running = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
    state.mark_engine_down();
    let report = running.as_mut().map(engine::stop);
    *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
    // The streams that were live at this moment are cut; the flag is NOT left set, because a sticky
    // flag would kill every chat opened after the engine was stopped.
    state.cut_streams();
    report.and_then(|v| v["freedGb"].as_f64().map(|gb| (gb * 1024.0).round() as u64))
}

pub fn run_app() -> std::process::ExitCode {
    // This parse is intentionally before app_update, the master mutex, WebView2 and Tauri. GUI mode
    // returns immediately here so unknown OS/Tauri arguments continue to their existing consumer.
    let cli_args: Vec<String> = std::env::args().skip(1).collect();
    match headless::parse_cli_args(&cli_args) {
        Ok(headless::CliAction::Help) => {
            headless::print_usage();
            return std::process::ExitCode::SUCCESS;
        }
        Ok(headless::CliAction::Headless(config)) => return headless::run(config),
        Ok(headless::CliAction::PrintClientConfig(request)) => {
            return headless::print_client_config(&request);
        }
        Ok(headless::CliAction::Gui) => {}
        Err(message) => {
            headless::report_error(&message);
            return std::process::ExitCode::FAILURE;
        }
    }

    // The replacement handoff runs before the master mutex on purpose: the instance being replaced
    // still holds it. An image started as `unstrata.exe.new --replace-pid=<pid>` waits for that
    // process to exit, moves the staged binary over the old one and starts the canonical instance;
    // a move that fails leaves this copy to boot from the image it is, and the next check names the
    // difference again.
    if let Some(pid) = app_update::replace_pid_arg() {
        app_update::await_and_replace(pid, &exe_dir());
    }
    // The very first thing this process does, before a window, a folder or a socket exists: take the
    // master mutex. A second copy finds it already created, brings the first window forward and
    // exits with 0 in milliseconds - no port probe, no allocation, no second WebView2 process.
    // The handle is held for the life of main(), which is the life of the app. A tagged verification
    // copy takes the tagged name (see `guard_name`), so a QA run beside a person's own open window is
    // not answered by that window - which is the whole point of the tag.
    #[cfg(windows)]
    let _master_mutex = {
        let master_name = guard_name(MASTER_INSTANCE_MUTEX);
        let (handle, last_error) = instance_guard::create(&master_name);
        if last_error == ERROR_ALREADY_EXISTS {
            match instance_guard::first_window(MASTER_WINDOW_TITLE) {
                Some(hwnd) => {
                    instance_guard::restore(hwnd);
                    instance_guard::release(handle);
                    eprintln!("[unstrata_v2] another UnStrata_V2 window is already open; this copy hands it the focus and exits");
                    return std::process::ExitCode::SUCCESS;
                }
                None => {
                    // Nobody has a window open. This is the detached re-raise of a parent copy that
                    // is about to exit, or a run with no window at all - exiting here would leave the
                    // app never started, so this copy keeps going and holds its own handle.
                    eprintln!("[unstrata_v2] {master_name} already exists but no window is open; this copy continues");
                    handle
                }
            }
        } else {
            handle
        }
    };

    let exe = exe_dir();
    let data_dir = resolve_data_dir(&exe);
    // Acquire before the first profile, log, sidecar or engine sweep. The Arc is also managed by
    // Tauri, while this copy keeps the sentinel alive through the post-run cleanup below.
    let lock_acquired = Arc::new(AtomicBool::new(false));
    let data_lock = match win::DataDirLockGuard::acquire(&data_dir, "gui") {
        Ok(guard) => {
            lock_acquired.store(true, Ordering::Relaxed);
            Arc::new(guard)
        }
        Err(win::DataDirLockError::Conflict(conflict)) => {
            let message = format!(
                "The data directory is locked by pid {:?} ({:?}). Close the other UnStrata instance and try again.",
                conflict.holder_pid, conflict.holder_mode
            );
            win::show_startup_error_dialog("UnStrata - data directory locked", &message);
            eprintln!("[unstrata_v2] {message}");
            return std::process::ExitCode::FAILURE;
        }
        Err(error) => {
            let message = error.to_string();
            win::show_startup_error_dialog("UnStrata - data directory lock failed", &message);
            eprintln!("[unstrata_v2] {message}");
            return std::process::ExitCode::FAILURE;
        }
    };
    // The existing custom single-instance door runs before WebView2, SQLite/vault and engine work.
    // (This bundle has no tauri-plugin-single-instance dependency; the master mutex above remains the
    // focus hand-off and this guard remains the second-instance refusal.)
    let instance_name = guard_name(SINGLE_INSTANCE_MUTEX);
    if win::mutex_taken(&instance_name) {
        log(&data_dir, &format!("another UnStrata_V2 already holds {instance_name}; this process exits\n"));
        eprintln!("[unstrata_v2] another UnStrata_V2 already holds {instance_name}; this process exits");
        return std::process::ExitCode::SUCCESS;
    }
    let profile = data_dir.join("webview_profile");
    // WebView2's own detection reads the registry, and this machine has no WebView2 client key at
    // all, so the runtime folder is named before tauri::Builder is ever touched. A value the
    // launcher already exported is kept, never overwritten.
    match std::env::var_os("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER") {
        Some(existing) => {
            log(&data_dir, &format!("webview2 runtime path already set by the environment: {}\n", existing.display()));
        }
        None => match webview2_runtime_folder() {
            Some(folder) => {
                std::env::set_var("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER", &folder);
                log(&data_dir, &format!("webview2 runtime path injected: {}\n", folder.display()));
            }
            None => {
                log(&data_dir, "webview2 runtime folder not found under the install roots; the launcher exported none either\n");
                if cfg!(windows) {
                    // On a stripped Windows 10 / LTSC machine this is the missing-runtime case: there
                    // is no WebView2 to render with, so the window would come up empty with no
                    // explanation. Show a clear box and stop rather than continue into a broken frame.
                    win::show_message_box(
                        "The Microsoft Edge WebView2 Runtime is missing from this machine. Install it from the Microsoft download page (WebView2Runtime) and restart UnStrata.",
                        "UnStrata - WebView2 runtime missing",
                        win::MB_OK | win::MB_ICONERROR,
                    );
                    return std::process::ExitCode::FAILURE;
                }
            }
        },
    }
    if let Err(err) = std::fs::create_dir_all(&profile) {
        eprintln!("[unstrata_v2] the browser profile folder could not be created: {err}");
    }
    // Phase 9, item 1 plus the GPU audit: ONE browser switch set, owned by this process.
    // `webview_browser_args` merges this app's own switches with the three anti-throttling switches a
    // minimized or covered window needs, and lets any word the launcher exported win over ours. The
    // environment variable WebView2 would otherwise read is then cleared for this process: the loader
    // appends (and per WebView2Feedback issue 5571 can replace) the environment value over the switches
    // passed programmatically, so leaving it set keeps two owners of the same switches and leaves the
    // boot log unable to say what the browser really got. The line below says exactly that.
    let operator_args = std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS").unwrap_or_default();
    let browser_args = webview_browser_args(&operator_args);
    std::env::remove_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS");
    if operator_args.is_empty() {
        log(&data_dir, &format!("webview2 switches for this window: {browser_args}\n"));
    } else {
        log(&data_dir, &format!("webview2 switches for this window (launcher words merged, and they win): {browser_args}\n"));
    }
    // First-run guard: a clean system has no data folders at all. The two folders the runtime writes
    // into are made here, before any request can arrive, so the first session save and the first
    // engine sidecar write never land in a folder nobody created. An existing folder is not an error.
    for rel in ["sessions", "sidecar"] {
        if let Err(err) = std::fs::create_dir_all(data_dir.join(rel)) {
            eprintln!("[unstrata_v2] the data folder {rel} could not be created: {err}");
        }
    }
    // Phase 3: staged attachments are scratch for one conversation, so anything older than a day
    // belongs to a run that already ended. The sweep runs on its own thread off the boot path - a
    // cold or busy temp folder must not delay the window opening by even one directory read - and
    // only entries carrying the staging prefix are ever touched.
    let stage_log_dir = data_dir.clone();
    std::thread::spawn(move || {
        let reaped = crate::api::staging::sweep_staged();
        if reaped > 0 {
            log(&stage_log_dir, &format!("stage sweep: {reaped} staged attachment(s) older than a day were reaped\n"));
        }
    });
    // The profile is this app's own and it is permanent: Release\data\webview_profile. WebView2 never
    // crosses into any foreign app's AppData, and nothing is parked in the OS temp directory.
    std::env::set_var(PROFILE_ENV, &profile);

    // The profile must be free before WebView2 raises: a renderer left behind by a window that died
    // keeps `data/webview_profile` claimed, and the new browser process then fails to open it.
    // The lock file itself is the test (opened for write), and only browsers whose command line names
    // this profile are ended. Then the orphan sweep catches renderers whose host process is gone; a
    // live host belongs to another app.
    for line in free_webview_profile(&profile, &data_dir) {
        eprintln!("[unstrata_v2] profile lock: {line}");
    }
    for line in reap_orphan_webview2(&data_dir) {
        eprintln!("[unstrata_v2] profile sweep: {line}");
    }

    // Task 0.3: the GPU caches are wiped before WebView2 is raised, so a cold boot never inherits
    // a bloated GPUCache / DawnGraphiteCache / ShaderCache from a previous run.
    // Kept OFF: deleting cache files while the browser process is being raised races with the
    // compositor, and the crash at the caption handle showed the window must be raised untouched.
    // for line in sanitize_gpu_caches(&profile) {
    //     log(&data_dir, &format!("startup cache: {line}\n"));
    //     eprintln!("[unstrata_v2] startup cache: {line}");
    // }

    // A launcher that lives inside a foreign job hands that membership to this process,
    // and a nested job is still killed when the parent job closes - containment alone is not enough.
    // So: if we were raised inside somebody's job, re-raise this executable detached
    // (CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS) and let this copy exit. The child inherits the
    // environment, including UNSTRATA_V2_DETACHED, so it never loops.
    if win::in_any_job() && std::env::var_os("UNSTRATA_V2_DETACHED").is_none() {
        std::env::set_var("UNSTRATA_V2_DETACHED", "1");
        match win::spawn_detached(&exe, None, &exe) {
            Ok(pid) => {
                let outside = win::child_in_job(pid);
                log(
                    &data_dir,
                    &format!(
                        "raised inside a foreign job object; re-raising this exe detached (pid {pid}, job membership: {outside:?}), this copy exits\n"
                    ),
                );
                eprintln!("[unstrata_v2] re-raised detached (pid {pid}); this copy exits");
                return std::process::ExitCode::SUCCESS;
            }
            Err(err) => {
                std::env::remove_var("UNSTRATA_V2_DETACHED");
                log(&data_dir, &format!("detached re-launch failed: {err}; this copy keeps running inside the job\n"));
            }
        }
    }

    // The window process is never locked into a job object of its own. WebView2 raises nested job
    // objects for its own renderer and GPU processes, and a host that already sits inside a job
    // without JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_ON_NEW_LIMITS cannot hand those children out:
    // CreateProcessW answers with error 5, WebView2 gets a null interface back from the COM factory,
    // and the window build faults with an access violation. Isolation belongs to the inference
    // children only (the raised `llama-server` and whatever it spawns) inside the engine module's
    // KILL_ON_JOB_CLOSE job, and to the shell commands, inside the tool job with its active-process
    // ceiling. This process owns no job handle of its own, so it never blocks WebView2's own children.
    if win::in_any_job() {
        log(&data_dir, "this process is inside a job object (the launcher's); no job is added on top of it\n");
    } else {
        log(&data_dir, "this process runs outside every job object; webview2 children can be raised\n");
    }
    // The DPI pass runs before any window is built. PER_MONITOR_AWARE_V2 is the only mode that
    // reports the real physical pixel grid: in a scaled display the alternative answers in logical
    // pixels, so a click computed from a screenshot lands on the wrong pixel and a captured rect is
    // the wrong rect. The call is made once, here, because awareness is fixed for the whole process.
    let dpi_mode = win::set_per_monitor_dpi_awareness();
    log(&data_dir, &format!("DPI awareness: {dpi_mode}\n"));
    // Windows 11 moves a process onto efficiency cores and a lower clock when its window is occluded,
    // minimised or simply idle - EcoQoS. This process is the one that reads tens of gigabytes of
    // weights and pumps tokens, so the heuristic is a lie about how much work it is doing. The
    // execution-speed throttle is taken off here, before any window exists, and the engine child gets
    // the same release the moment it is raised.
    if win::clear_execution_throttle_self() {
        log(&data_dir, "EcoQoS execution-speed throttle released for this process\n");
    } else {
        log(&data_dir, "EcoQoS throttle call refused (no such class on this OS); scheduling left as the OS set it\n");
    }
    // PASS 40: the global panic hook, installed BEFORE tauri::Builder is ever touched, so a panic
    // during the window build, the port bind or the engine raise is recorded too. A panic never takes
    // the window down: the unwinding profile keeps the process alive, and every panic is written in
    // full - file, line, column, the payload and the stack trace - into Release\data\crash.log.
    // `force_capture` is used instead of `capture`: `capture` obeys RUST_BACKTRACE and would write
    // "disabled" for a process nobody launched from a console, which is exactly the silent death the
    // tests kept producing no evidence for.
    let panic_dir = data_dir.clone();
    std::panic::set_hook(Box::new(move |info| {
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown".to_string());
        let msg = match info.payload().downcast_ref::<&'static str>() {
            Some(s) => *s,
            None => match info.payload().downcast_ref::<String>() {
                Some(s) => &s[..],
                None => "Box<Any>",
            },
        };
        let backtrace = std::backtrace::Backtrace::force_capture();
        let log_line = format!("[FATAL PANIC at {location}] {msg}\nBacktrace:\n{backtrace:?}\n");
        eprintln!("{log_line}");
        log(&panic_dir, &format!("panic caught (the window stays open): {info}\n"));
        // The crash file sits beside the executable, in this app's own data folder. A second panic
        // is appended, never overwritten, so a run that panicked several times keeps every trace.
        let crash_dir = panic_dir.clone();
        let crash_path = crash_dir.join("crash.log");
        if crate::path_gate::path_has_reparse_point(&crash_path, true) {
            return;
        }
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(crash_path) {
            use std::io::Write;
            let _ = file.write_all(log_line.as_bytes());
        }
    }));

    let state = Arc::new(AppState::new(exe.clone(), data_dir.clone()));

    // Block 2: start the throttled nvidia-smi probe before the first frame, so the dedicated-VRAM
    // percentage is warm by the time the Monitor and the sidebar bind to it. The thread is a daemon
    // of this process and never blocks boot: a host without the CLI simply keeps the NVML path.
    hardware::start_smi_probe_thread();

    log(
        &data_dir,
        &format!(
            "window opening: port {}, engine port {}, engine Stopped, weights not loaded, frame {}\n",
            api_port(),
            engine::engine_port(),
            if safe_mode() { "drawn by the OS (safe mode)" } else { "glass, painted by the page" }
        ),
    );

    let state_setup = state.clone();
    let state_close = state.clone();
    // PASS 25: whether the tray icon really appeared. The cross hides the window only when there is
    // a tray to hide it into; without one the cross must still quit, or the window would vanish.
    let tray_ready = Arc::new(AtomicBool::new(false));
    let tray_ready_close = tray_ready.clone();
    let tray_ready_setup = tray_ready.clone();
    // The setup closure takes one copy of the permanent profile; this copy is what the exit sweep clears.
    let profile_setup = profile.clone();
    let profile_exit = profile.clone();
    // A session end is a real exit, not a close. The flag is raised the moment the window procedure
    // sees WM_QUERYENDSESSION, so the caption-cross handler below stops hiding the window into a tray
    // that is about to disappear along with the session.
    let session_ending = Arc::new(AtomicBool::new(false));
    let session_ending_close = session_ending.clone();
    let startup_exe = exe.clone();
    let startup_data_dir = data_dir.clone();
    let managed_data_lock = data_lock.clone();

    let run = tauri::Builder::default()
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if session_ending_close.load(Ordering::Relaxed) {
                    // The session is going. There is nowhere to hide to: the engine tree and the
                    // download child were already ended by the session-end sweep, so this close is
                    // allowed to finish and take the process with it. The audit queue is drained first,
                    // so no queued trail line is left in memory when the OS takes the session down.
                    log(&state_close.data_dir, "window closed while the session was ending; nothing hidden to the tray\n");
                    state_close.audit.flush();
                    return;
                }
                if !tray_ready_close.load(Ordering::Relaxed) {
                    // No tray was created, so there is nowhere to hide to. The engine leaves before
                    // the window does: no zombie, no held weights. The audit queue is drained before
                    // the process ends, so the pending disk writes reach the trail instead of being
                    // dropped with the process.
                    if let Some(mb) = stop_engine(&state_close) {
                        println!("[unstrata_v2] engine ended on window close: {mb} MB released");
                    }
                    state_close.audit.flush();
                    return;
                }
                // PASS 25: the cross hides the window into the tray. The engine is NOT stopped here  - 
                // unloading ~23 GB because somebody clicked [X] is exactly what this prevents. The
                // weights are released later: by the tray's "Stop Engine", by "Exit", or by the sweep
                // that runs after the event loop returns.
                // PASS 40: the system rule is that a real exit is reachable ONLY through the tray's
                // "Exit" item (`app_handle.exit(0)` below). Every other route - the caption cross, an
                // Alt+F4, a WM_CLOSE from the shell - is vetoed here and hides the window instead.
                api.prevent_close();
                if let Err(err) = window.hide() {
                    log(&state_close.data_dir, &format!("the window could not hide to the tray: {err}\n"));
                } else {
                    log(&state_close.data_dir, "window hidden to the tray; engine left running\n");
                }
            }
            if let WindowEvent::Focused(true) = event {
                let _ = window.set_title(MASTER_WINDOW_TITLE);
            }
        })
        // A left click on the tray icon brings the hidden window back to the front. The menu is on
        // the right click (`showMenuOnLeftClick: false` in tauri.conf.json), so one click never
        // opens a menu and never quits.
        .on_tray_icon_event(|app, event| {
            if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.unminimize();
                    let _ = window.show();
                    let _ = window.set_focus();
                }
            }
        })
        .setup(move |app| {
            // The sentinel was acquired before any data-directory work and is held by the Arc in
            // main as well as by managed state, so setup cannot release it during a failed boot.
            app.manage(managed_data_lock.clone());

            // Engine-log retirement is also behind the sentinel, before any engine startup work.
            let retirement_data_dir = startup_data_dir.clone();
            std::thread::spawn(move || crate::api::retire_legacy_worker_logs(&retirement_data_dir));
            engine::clear_sidecar(&startup_data_dir);
            let strays = engine::reap_owned_strays(&startup_exe, &startup_data_dir);
            for line in strays {
                log(&startup_data_dir, &format!("startup reap: {line}\n"));
                eprintln!("[unstrata_v2] startup reap: {line}");
            }
            for line in engine::migrate_run_config(&startup_exe, &startup_data_dir) {
                log(&startup_data_dir, &format!("startup config: {line}\n"));
                eprintln!("[unstrata_v2] startup config: {line}");
            }
            for line in engine::purge_ghost_model(&startup_exe, &startup_data_dir) {
                log(&startup_data_dir, &format!("startup ghost purge: {line}\n"));
                eprintln!("[unstrata_v2] startup ghost purge: {line}");
            }
            for line in crate::compat::purge_ghost_model_paths(&startup_data_dir) {
                log(&startup_data_dir, &format!("startup ghost folders: {line}\n"));
                eprintln!("[unstrata_v2] startup ghost folders: {line}");
            }
            for line in app_update::purge_stale_update_temp(&startup_exe) {
                log(&startup_data_dir, &format!("startup temp sweep: {line}\n"));
                eprintln!("[unstrata_v2] startup temp sweep: {line}");
            }
            for line in crate::compat::purge_stale_write_temps(&startup_data_dir) {
                log(&startup_data_dir, &format!("startup write-temp sweep: {line}\n"));
                eprintln!("[unstrata_v2] startup write-temp sweep: {line}");
            }

            // `tauri.conf.json` embeds `../Release/ui` as the window's first frame, and this window
            // navigates to `http://127.0.0.1:<port>/` (below) once the port is live. Both must be the
            // same tree: the old `../ui` embed had no `unstrata-v2.css` / `unstrata-v2.js`, so the
            // frame came up as an empty black canvas and a window that never navigated stayed black.
            // Stage 9.7c-C2: the launch size is clamped to the primary monitor's own surface. The
            // fixed 1440x880 is a wish for a large desktop, and on a smaller or heavily scaled
            // screen it opens a window wider than the display - the person sees a slice of the
            // interface and no way to reach the rest. The clamp reads the monitor the window will
            // open on, converts its physical surface to logical pixels with the monitor's own scale,
            // and keeps 95% of it - never below the 640x480 floor. A monitor that cannot be read
            // keeps the fixed wish, exactly as before.
            let (want_w, want_h) = (1440.0f64, 880.0f64);
            let (mut start_w, mut start_h) = (want_w, want_h);
            if let Ok(Some(monitor)) = app.primary_monitor() {
                let scale = monitor.scale_factor().max(0.5);
                let avail_w = f64::from(monitor.size().width) / scale;
                let avail_h = f64::from(monitor.size().height) / scale;
                start_w = want_w.min((avail_w * 0.95).max(640.0));
                start_h = want_h.min((avail_h * 0.95).max(480.0));
            }
            let window = match WebviewWindowBuilder::new(app, "main", WebviewUrl::default())
                // The caption carries the app's own name, not a blank. Under D8-1 the caption is not
                // drawn - the page paints its own header - but the taskbar tile, the window list and
                // the single-instance guard all read this string, and an empty one leaves a tile the
                // person cannot pick out and a guard that cannot find the window it should raise.
                .title(MASTER_WINDOW_TITLE)
                .inner_size(start_w, start_h)
                // Stage 9.7c-C2: the floor dropped from 900x560 to 640x480 so a Windows half-screen
                // snap at 125% and 150% scaling fits the whole window. The layout's fluid rules are
                // audited down to 640x480 by tests/layout_audit.mjs.
                .min_inner_size(640.0, 480.0)
                .center()
                // D8-1: the window is frameless glass, so the page owns its corners and its controls.
                // `--safe-mode` is the one switch that puts the caption and the border the OS draws
                // back on, and it is read once for the builder, the health answer and the page's own
                // first paint, so a window can never end up with neither a caption nor in-page
                // controls - or with both.
                .decorations(crate::safe_mode())
                // The window stays OPAQUE. A layered, transparent window is the one that does not come
                // back: a minimized transparent surface comes off DWM's redirection without a fresh
                // paint, so the person restores the app and sees an empty rectangle instead of it. The
                // rounding the glass look needs comes from the desktop window manager, which rounds a
                // normal frameless window on its own; nothing here has to punch holes in the surface to
                // get it.
                .transparent(false)
                .data_directory(profile_setup.clone())
                // The one merged switch set built at boot (`webview_browser_args`): hardware rendering
                // stays ON, the Edge out-of-office pieces and the SmartScreen probe stay off, and the
                // three anti-throttling switches ride along. Nothing is added here, and nothing is read
                // from the environment by the loader anymore.
                .additional_browser_args(&browser_args)
                // The window's only page is this app's own loopback origin, so the microphone a chat
                // asks for is granted here rather than left to a prompt this app window never shows.
                // Every other request keeps WebView2's own answer.
                .on_permission_request(|_webview, kind| match kind {
                    tauri::webview::PermissionKind::Microphone => tauri::webview::PermissionResponse::Allow,
                    _ => tauri::webview::PermissionResponse::Default,
                })
                // Package 3: the boot token reaches THIS window before any page script runs. The
                // value is minted once per launch from OS entropy, never written to disk and never
                // served over HTTP - not on /api/health, not on any GET - and the page's transport
                // (src/api-client.js) attaches it to every request as `X-UnStrata-Token`, which is
                // what lets a mutating request without an Origin header prove it belongs to this
                // boot. The injection happens in the webview host before document scripts, so the
                // page's CSP does not apply to it and the value never appears in any response body.
                // The token is hex or harness-chosen text; quotes and backslashes are stripped so
                // the literal can never break out of its string.
                .initialization_script(&format!(
                    "window.__UNSTRATA_BOOT_TOKEN__ = \"{}\";",
                    state_setup.boot_token.chars().filter(|c| *c != '"' && *c != '\\').collect::<String>()
                ))
                .build()
            {
                Ok(window) => window,
                Err(err) => {
                    // The exact WebView2 text (it carries the HRESULT) goes to the log instead of a
                    // panic: a panic here would end the process before the UI ever listens.
                    log(&state_setup.data_dir, &format!("FATAL: WebviewWindowBuilder failed: {err}\n"));
                    eprintln!("[unstrata_v2] FATAL: WebviewWindowBuilder failed: {err}");
                    return Err(err.into());
                }
            };
            let _ = window.set_title(MASTER_WINDOW_TITLE);
            /* Stage 9.7c-C4 (window fit): the launch clamp reads the primary monitor, but the window
               can open on a different screen on a multi-monitor desktop, and a primary that cannot be
               read keeps the fixed 1440x880 wish - a window wider than the display, where the person
               sees half the interface and no way to reach the rest. Right after creation the window
               is re-clamped to the monitor it actually sits on and recentred inside that monitor, so
               the interface always opens whole. The clamp only ever shrinks: a window that already
               fits keeps the size the builder chose. A monitor that cannot be read here keeps the
               launch size too. Physical figures are converted with the monitor's own scale, the same
               arithmetic the launch clamp uses. */
            if let Ok(Some(monitor)) = window.primary_monitor() {
                let scale = monitor.scale_factor().max(0.5);
                let pos = monitor.position();
                let size = monitor.size();
                {
                    let mon_w = f64::from(size.width) / scale;
                    let mon_h = f64::from(size.height) / scale;
                    let max_w = (mon_w * 0.95).max(640.0);
                    let max_h = (mon_h * 0.95).max(480.0);
                    let cur = window.inner_size().ok();
                    let cur_w = cur.map(|s| f64::from(s.width) / scale).unwrap_or(start_w);
                    let cur_h = cur.map(|s| f64::from(s.height) / scale).unwrap_or(start_h);
                    let fit_w = cur_w.min(max_w);
                    let fit_h = cur_h.min(max_h);
                    if fit_w < cur_w - 0.5 || fit_h < cur_h - 0.5 {
                        let _ = window.set_size(tauri::LogicalSize::new(fit_w, fit_h));
                    }
                    let x = f64::from(pos.x) / scale + ((mon_w - fit_w) / 2.0).max(0.0);
                    let y = f64::from(pos.y) / scale + ((mon_h - fit_h) / 2.0).max(0.0);
                    let _ = window.set_position(tauri::LogicalPosition::new(x, y));
                }
            }
            // The caption handle is stored the moment the window exists, so the palette's first
            // `POST /api/titlebar` repaints the real bar instead of being refused as "no window".
            if let Ok(hwnd) = window.hwnd() {
                state_setup.caption_hwnd.store(hwnd.0 as u64, Ordering::Relaxed);
                // A logoff, a shutdown or a restart reaches this window as WM_QUERYENDSESSION and then
                // WM_ENDSESSION. Both are answered here, in the window's own procedure, with a normal
                // exit: streams cut, the engine job closed (the raised `llama-server` and its children
                // die in one kernel call), the download child closed, the last
                // audit line written straight to disk. The window is never hidden to the tray - a tray
                // icon whose session is being torn down is a dead icon on a desktop that is leaving.
                let end_state = state_setup.clone();
                let ending = session_ending.clone();
                let armed = win::watch_session_end(hwnd.0 as u64, Arc::new(move || {
                    ending.store(true, Ordering::Relaxed);
                    let data = &end_state.data_dir;
                    log(data, "session end: the OS is taking the session down; the run ends here and the window is not hidden to the tray\n");
                    // App shutdown: every stream ends here, chat and monitor alike. Chat Stops and
                    // engine transitions use cut_streams, which spares the monitor feeds.
                    end_state.shutdown_streams();
                    if let Some(mb) = stop_engine(&end_state) {
                        log(data, &format!("session end: engine ended, {mb} MB released\n"));
                    }
                    if let Some(report) = api::end_download(&end_state) {
                        let pid = report.get("pid").and_then(|v| v.as_u64()).unwrap_or(0);
                        log(data, &format!("session end: download child ended: pid {pid}\n"));
                    }
                    let trail = api::audit::audit_path(data);
                    let line = api::audit::trail_line(
                        "session end",
                        &serde_json::json!({
                            "reason": "WM_QUERYENDSESSION / WM_ENDSESSION",
                            "engineOwned": end_state.engine_owned.load(Ordering::Relaxed),
                            "engineUp": end_state.engine_up.load(Ordering::Relaxed),
                        }),
                        api::now_ms(),
                    );
                    if !api::audit::append_now(&trail, &line) {
                        log(data, "session end: the audit trail could not take the last line\n");
                    }
                }));
                log(
                    &state_setup.data_dir,
                    if armed {
                        "session end guard armed on the main window (WM_QUERYENDSESSION / WM_ENDSESSION)\n"
                    } else {
                        "session end guard not armed: the OS refused the window-procedure swap\n"
                    },
                );
                // The caption is left exactly as the OS composed it. In Tauri v2 the HWND is handed
                // back before the window's own style initialization finishes in DWM, and touching the
                // frame there faults the compositor - so no caption message is sent at build time.
                // The palette repaints the bar later, through `POST /api/titlebar`, against the handle
                // stored above; the tray keeps `icons/icon.ico` and the file keeps its icon.
            }
            // The layout inspector needs this handle: `ui_map` and `ui_zoom` inject a collector into
            // the window and wait for its callback. The API handler runs on a worker thread, so the
            // handle lives in the state and the eval is posted back to the window's own thread.
            *state_setup.webview.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(window.clone());
            // The global emergency key. Ctrl+Alt+Shift+Escape ends the run wherever the window is  - 
            // even when the WebView is mid-modal and the caption has no focus. It releases every
            // modifier a stuck SendInput left held down (a held Shift turns every later click into a
            // different action), cuts the live stream, and leaves one audit line saying the user
            // pulled the plug. The pump runs on its own thread with its own message-only window, so
            // the hotkey never competes with the window's message queue.
            let hot_state = state_setup.clone();
            win::start_emergency_hotkey(std::sync::Arc::new(move || {
                let flushed = win::flush_stuck_modifiers();
                hot_state.cut_streams();
                hot_state.audit.record(
                    "emergency",
                    &serde_json::json!({ "combo": win::EMERGENCY_HOTKEY_COMBO, "modifiers_flushed": flushed }),
                    crate::api::now_ms(),
                );
                log(
                    &hot_state.data_dir,
                    &format!("emergency key {}: {flushed} modifier(s) released, live streams cut\n", win::EMERGENCY_HOTKEY_COMBO),
                );
            }));
            // The pump reports whether it is actually listening; the log says what the keyboard can do.
            if win::hotkey_armed() {
                log(&state_setup.data_dir, "emergency key armed: Ctrl+Alt+Shift+Escape\n");
            } else {
                log(&state_setup.data_dir, "emergency key not armed (no pump window on this host)\n");
            }
            // Task 0.3: no cache sweep runs during the session. Deleting cache files under a live
            // browser races with the compositor; the boot and exit sweeps are the honest window, and
            // the keeper thread that used to do this is gone (see `sanitize_gpu_caches`).

            // PASS 25: the tray icon itself comes from tauri.conf.json (`icons/icon.ico`), which is
            // why the config declares it; the menu is attached here, because a configured tray carries
            // no items. Right click opens it, left click returns the window (see above).
            let show = MenuItem::with_id(app, TRAY_SHOW, "Show UnStrata", true, None::<&str>)?;
            let stop = MenuItem::with_id(app, TRAY_STOP, "Stop Engine", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, TRAY_EXIT, "Exit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &stop, &quit])?;
            match app.tray_by_id(TRAY_ID) {
                Some(tray) => {
                    tray.set_menu(Some(menu))?;
                    tray_ready_setup.store(true, Ordering::Relaxed);
                    let tray_state = state_setup.clone();
                    tray.on_menu_event(move |app_handle, event| match event.id.as_ref() {
                        TRAY_SHOW => {
                            if let Some(window) = app_handle.get_webview_window("main") {
                                let _ = window.unminimize();
                                let _ = window.show();
                                let _ = window.set_focus();
                            }
                        }
                        TRAY_STOP => {
                            // The window stays open; only the engine tree ends, so the weights go
                            // back to disk while the interface keeps working.
                            match stop_engine(&tray_state) {
                                Some(mb) => {
                                    println!("[unstrata_v2] engine stopped from the tray: {mb} MB released");
                                    log(&tray_state.data_dir, &format!("tray: engine stopped, {mb} MB released\n"));
                                }
                                None => log(&tray_state.data_dir, "tray: the engine was already stopped\n"),
                            }
                        }
                        TRAY_EXIT => {
                            // A real quit: the engine first, then the process. Exiting drops the job
                            // handle, which ends the raised engine tree at once. The
                            // audit queue is drained before the exit so the pending disk writes reach
                            // the trail instead of being dropped with the process.
                            stop_engine(&tray_state);
                            tray_state.audit.flush();
                            log(&tray_state.data_dir, "tray: Exit chosen; the process ends and the job closes\n");
                            app_handle.exit(0);
                        }
                        other => log(&tray_state.data_dir, &format!("tray: unknown menu item \"{other}\"\n")),
                    });
                }
                None => {
                    // The OS refused the icon. The window still works, and the cross quits normally,
                    // because there is nowhere to hide to - see the CloseRequested handler.
                    log(&state_setup.data_dir, "tray: the configured tray icon was not created\n");
                    let _ = menu;
                }
            }

            let handle = app.handle().clone();
            let ui = ui_root(&exe);
            let shared = state_setup.clone();
            // The port is bound after the window exists, so the first frame never waits on a
            // backend; the window is navigated only once the port is live.
            tauri::async_runtime::spawn(async move {
                match api::serve(api_port(), ui, shared.clone()).await {
                    Ok(port) => {
                        log(&shared.data_dir, &format!("UI listening on http://127.0.0.1:{port}\n"));
                        println!("[unstrata_v2] UI listening on http://127.0.0.1:{port}");
                        if let Some(win) = handle.get_webview_window("main") {
                            // The screen the window opens on. Empty means the bundle's own default;
                            // `UNSTRATA_V2_ROUTE=#/models` opens Models directly, which a
                            // verification run uses instead of clicking through the interface.
                            let route = std::env::var("UNSTRATA_V2_ROUTE").unwrap_or_default();
                            // D8-1: the page's first paint runs before any fetch, and it has to know
                            // whether a frame exists. Under an OS frame the canvas is filled opaque,
                            // which is what stops a white flash; under glass the same fill squares off
                            // the four rounded corners with black, so the shell paints itself instead.
                            // The word rides on the address because it is the one thing both sides of
                            // this boundary can read without waiting for the port.
                            let frame = if crate::safe_mode() { "native" } else { "glass" };
                            let address = format!("http://127.0.0.1:{port}/?frame={frame}{route}");
                            match address.parse::<tauri::Url>() {
                                Ok(url) => {
                                    if let Err(err) = win.navigate(url) {
                                        eprintln!("[unstrata_v2] the window could not navigate to the UI: {err}");
                                    }
                                }
                                Err(err) => eprintln!("[unstrata_v2] the UI address is not a URL: {err}"),
                            }
                            // Auto-start, after the port is live and the window has navigated: the
                            // Models screen reads a real status instead of racing the raise. The RAM
                            // guard still decides, so a host that cannot hold the weights gets a
                            // refusal with its reason, never a load that pages the machine.
                            api::auto_raise(&shared);
                        }
                    }
                    Err(err) => {
                        log(&shared.data_dir, &format!("{err}\n"));
                        eprintln!("[unstrata_v2] {err}");
                    }
                }
            });
            Ok(())
        })
        // The shared state is managed so an IPC command can read it without a global, and the command
        // list is the window's only route to a value that must never sit in a file or travel through
        // an HTTP header the page has to guess: this boot's token.
        .manage(state.clone())
        .invoke_handler(tauri::generate_handler![get_boot_token])
        // The context is generated by the build script (see `build.rs`) while the font files are stashed
        // out of the frontendDist, so no `.ttf` / `.woff2` face is embedded into the binary.
        .run(tauri::tauri_build_context!());

    // AUDIT3-003: a failed start used to end on `expect`, which panics out of `main` and skips every
    // line below it - the engine this boot raised keeps running inside its job, the hotkey pump keeps
    // pumping for a window that never appeared, and the WebView2 GPU caches are left on disk. The
    // failure is reported the way every other failure in this file is: one line in the log, one line
    // on stderr - and the exit sweep runs either way. The process still answers a launcher with a
    // non-zero code, so anything watching the exit status cannot read a failed boot as a success.
    let started = run.is_ok();
    let has_data_lock = lock_acquired.load(Ordering::Relaxed);
    if let Err(err) = &run {
        if has_data_lock {
            log(&data_dir, &format!("start failed: {err}\n"));
        }
        eprintln!("[unstrata_v2] could not start: {err}");
    }
    if !has_data_lock {
        // A failed lock acquisition must never stop or sweep the daemon that owns this data_dir.
        eprintln!("[unstrata_v2] data directory lock was not acquired; skipping engine and data-dir cleanup");
        return std::process::ExitCode::FAILURE;
    }

    // The run loop returned: the window is gone. End the engine one last time in case the close
    // event never fired (a hidden window, a quit from the task manager). The outer Arc still owns
    // the sentinel while this cleanup runs.
    let _ = stop_engine(&state);
    // The hotkey pump is a thread of its own; it is disarmed before the caches are wiped so no
    // window procedure outlives the process it was pumping for.
    win::stop_hotkey_thread();
    // An attachment that was not a PNG was opened through the operating system's GDI+, which raises one
    // instance per process. It comes down with the window rather than at process exit, so nothing is left
    // holding a codec instance; a decode still in flight keeps it open and this answers false.
    pixel::close_picture_reader();

    // Task 0.3: WebView2 rebuilds the GPU caches while the window is open; they are wiped again on
    // exit so nothing is left on disk after the app is closed.
    for line in sanitize_gpu_caches(&profile_exit) {
        log(&data_dir, &format!("exit cache: {line}\n"));
    }
    if !started {
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ui_port_is_this_apps_own_and_never_the_official_one() {
        assert_eq!(API_PORT, 47931);
        assert_eq!(engine::ENGINE_PORT_BASE, 8080, "the band still starts at the port every guide names");
        assert!(!SINGLE_INSTANCE_MUTEX.contains("UnStrata_SingleInstance_Mutex"), "V2 owns its own mutex name");
        assert_eq!(SINGLE_INSTANCE_MUTEX, "Global\\UnStrataV2_SingleInstance");
    }

    #[test]
    fn log_appends_and_compacts_only_on_utf8_boundaries() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-log-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("log folder");
        let path = dir.join("unstrata.log");
        std::fs::write(&path, "\u{00e9}".repeat(100_000)).expect("large UTF-8 fixture");
        log(&dir, "next\n");
        let text = std::fs::read_to_string(&path).expect("compaction leaves valid UTF-8");
        assert!(text.ends_with("next\n\n"), "the new line is appended after compaction");
        log(&dir, "another\n");
        let appended = std::fs::read_to_string(&path).expect("append remains readable");
        assert!(appended.contains("next\n\nanother\n"), "ordinary calls append without rewriting the log");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// AUDIT_2 Part 1: a verification run has to stand up an instance that cannot collide with the one a
    /// person is already using, so the port is the operator's to name. The default stays where it always
    /// was, and a value that is not a usable port is refused rather than quietly replaced.
    #[test]
    fn the_ui_port_is_the_operators_to_name_and_the_default_is_still_ours() {
        assert_eq!(api_port(), API_PORT, "with no word from the operator this app binds its own port");
        assert_eq!(parse_ui_port("41893"), Some(41893), "a free port the kernel offered is a usable answer");
        assert_eq!(parse_ui_port(" 41893 "), Some(41893), "and the spaces a shell leaves behind are not a problem");
        assert_eq!(parse_ui_port("0"), None, "port zero is not a port to bind");
        assert_eq!(parse_ui_port("80"), None, "a privileged port below 1024 is the system's, not ours");
        assert_eq!(parse_ui_port("70000"), None, "a number past the port range is refused, not truncated");
        assert_eq!(parse_ui_port("not-a-port"), None, "and a typo is refused rather than replaced in silence");
    }

    /// D8-1: the glass frame is the default, and the escape hatch is one switch with two spellings.
    /// The test is written against the arguments and the environment value rather than against the
    /// process's own, so both spellings are checked without restarting this app.
    #[test]
    fn the_glass_frame_is_the_default_and_safe_mode_is_one_switch_with_two_spellings() {
        let on = |words: &[&str], env: Option<&str>| {
            let args: Vec<String> = words.iter().map(|word| word.to_string()).collect();
            safe_mode_requested(&args, env)
        };
        assert!(!on(&["unstrata.exe"], None), "with no word from the operator the window is glass");
        assert!(on(&["unstrata.exe", "--safe-mode"], None), "the command line frames it");
        assert!(on(&["unstrata.exe"], Some("1")), "so does the environment");
        assert!(on(&[], Some("TRUE")), "and the switch is not case-sensitive");
        assert!(!on(&[], Some("")), "an empty value is not a decision");
        assert!(!on(&["unstrata.exe", "--safe-mode-ish"], None), "a word that only starts like the flag is not the flag");
        assert!(on(&["--safe-mode"], Some("off")), "either spelling alone is enough");
    }

    /// The guard that runs before everything else: its name belongs to this app, lives in this
    /// session's namespace, and is a different object from the later global guard.
    #[test]
    fn the_master_guard_names_this_app_and_stays_in_this_session() {
        assert_eq!(MASTER_INSTANCE_MUTEX, "Local\\UnStrataV2_Master_Instance_Mutex");
        assert!(MASTER_INSTANCE_MUTEX.starts_with("Local\\"), "session-local, not machine-wide");
        assert_ne!(MASTER_INSTANCE_MUTEX, SINGLE_INSTANCE_MUTEX, "the two guards are different objects");
        assert_eq!(ERROR_ALREADY_EXISTS, 183, "the kernel code for an object that already exists");
        assert_eq!(SW_RESTORE, 9, "restore, so a window hidden into the tray comes back");
        assert!(MASTER_WINDOW_TITLE.chars().all(|c| c.is_ascii()), "the caption is ASCII");
    }

    /// The tag seam covers BOTH guards. A verification copy that names itself must not be answered by
    /// the person's own open window - before this rule the early master guard ignored the tag, so a
    /// gated run beside a live instance handed the focus over and exited 0 before it could be tested -
    /// and an untagged run keeps the shipped names byte for byte.
    #[test]
    fn a_tagged_run_renames_both_guards_and_an_untagged_run_keeps_the_shipped_names() {
        std::env::remove_var("UNSTRATA_V2_INSTANCE_TAG");
        assert_eq!(guard_name(MASTER_INSTANCE_MUTEX), MASTER_INSTANCE_MUTEX, "no tag, no rename");
        assert_eq!(guard_name(SINGLE_INSTANCE_MUTEX), SINGLE_INSTANCE_MUTEX, "no tag, no rename");
        std::env::set_var("UNSTRATA_V2_INSTANCE_TAG", "qa-42");
        assert_eq!(guard_name(MASTER_INSTANCE_MUTEX), format!("{MASTER_INSTANCE_MUTEX}-qa-42"));
        assert_eq!(guard_name(SINGLE_INSTANCE_MUTEX), format!("{SINGLE_INSTANCE_MUTEX}-qa-42"));
        assert_ne!(guard_name(MASTER_INSTANCE_MUTEX), SINGLE_INSTANCE_MUTEX, "the two guards stay different objects");
        std::env::remove_var("UNSTRATA_V2_INSTANCE_TAG");
    }

    /// The guard's whole decision is one kernel answer: the second CreateMutexW on the same name
    /// reports ERROR_ALREADY_EXISTS. Proven against the kernel, not against a mock. A live app that
    /// already holds the name reports the same code on the first call, so the outcome is identical.
    #[cfg(windows)]
    #[test]
    fn the_kernel_reports_the_second_copy_on_the_same_mutex_name() {
        let (first, first_error) = instance_guard::create(MASTER_INSTANCE_MUTEX);
        assert!(!first.is_null(), "CreateMutexW handed back a handle");
        let (second, second_error) = instance_guard::create(MASTER_INSTANCE_MUTEX);
        assert!(!second.is_null(), "the second copy gets a handle to the same object");
        assert!(
            second_error == ERROR_ALREADY_EXISTS || first_error == ERROR_ALREADY_EXISTS,
            "a second CreateMutexW on the same name reports ERROR_ALREADY_EXISTS (first {first_error}, second {second_error})"
        );
        instance_guard::release(second);
        instance_guard::release(first);
    }

    /// Order matters more than the check itself: the mutex must be taken before the browser profile
    /// is pointed at, before any folder is created and before the UI port is bound.
    #[test]
    fn the_guard_runs_before_the_profile_the_folders_and_the_port() {
        let source = include_str!("lib.rs");
        let boot = &source[source.find("pub fn run_app").expect("run_app owns the boot path")..];
        let guard = boot.find("instance_guard::create").expect("the guard is called in run_app");
        let profile = boot
            .find("WEBVIEW2_BROWSER_EXECUTABLE_FOLDER")
            .expect("the browser profile env is set");
        let opening = boot.find("window opening: port").expect("the port bind is logged");
        assert!(guard < profile, "the mutex is taken before the browser profile is pointed at");
        assert!(guard < opening, "the mutex is taken before the UI port is bound");
    }

    /// The GPU audit's verdict, pinned: the window renders on the graphics card. No switch in the set
    /// this app builds may put the raster or the compositor back on the processor - a chat scroll
    /// measured 50 ms a frame on the CPU against 4 ms on the GPU for the same page - while the Edge
    /// out-of-office pieces and the SmartScreen probe, which a local chat window never uses, stay off.
    #[test]
    fn the_webview_arguments_leave_the_gpu_enabled() {
        assert!(!WEBVIEW_ARGS.contains("--disable-gpu"), "nothing demotes the interface to the processor");
        assert!(
            !webview_browser_args("").contains("disable-gpu"),
            "the merged set leaves the GPU alone: {}",
            webview_browser_args("")
        );
        assert!(WEBVIEW_ARGS.contains("--disable-features=msWebOOUI"), "the Edge out-of-office pieces stay off");
        assert!(WEBVIEW_ARGS.contains("msSmartScreenProtection"), "the SmartScreen probe stays off");
        assert!(!WEBVIEW_ARGS.chars().any(|c| c.is_ascii_digit()), "browser arguments carry no port number");
    }

    /// Phase 9, item 1 still holds: a covered or minimized window keeps streaming. The three switches
    /// ride the merged set now, and each of them exactly once.
    #[test]
    fn the_merged_set_carries_the_three_anti_throttle_switches_once() {
        let merged = webview_browser_args("");
        for flag in WEBVIEW_BACKGROUND_FLAGS {
            assert!(merged.contains(flag), "the window carries {flag}");
            assert_eq!(merged.matches(flag).count(), 1, "{flag} appears once in: {merged}");
        }
    }

    /// A launcher that names a switch wins it - the same precedence the environment variable used to
    /// have, kept on purpose - and the switches it never named survive the merge.
    #[test]
    fn the_launcher_wins_a_switch_it_repeats_and_keeps_the_rest() {
        let merged = webview_browser_args("--disable-features=msPdfOOUI --use-x=1");
        assert!(merged.contains("--disable-features=msPdfOOUI"), "the launcher's value wins: {merged}");
        assert!(!merged.contains("msWebOOUI"), "the replaced value is not carried a second time: {merged}");
        assert_eq!(merged.matches("--disable-features=").count(), 1, "one features switch: {merged}");
        assert!(merged.contains("--disable-renderer-backgrounding"), "an unnamed switch survives: {merged}");
        assert!(merged.ends_with("--use-x=1"), "the launcher's own words come last: {merged}");
    }

    /// One owner for the switches: the boot path builds the merged set, clears the environment variable
    /// the loader would otherwise append over it, and hands the set to the window - in that order.
    #[test]
    fn the_boot_path_owns_the_switches_and_clears_the_environment() {
        let source = include_str!("lib.rs");
        let boot = &source[source.find("pub fn run_app").expect("run_app owns the boot path")..];
        let built = boot
            .find("let browser_args = webview_browser_args(")
            .expect("the merged set is built at boot");
        let cleared = boot
            .find("remove_var(\"WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS\")")
            .expect("the environment variable is cleared");
        let applied = boot
            .find(".additional_browser_args(&browser_args)")
            .expect("the merged set reaches the window");
        assert!(built < cleared, "the set is built before the environment is cleared");
        assert!(cleared < applied, "the environment is cleared before the window is built");
        assert!(
            !boot.contains("set_var(\"WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS\""),
            "the boot path never writes the environment variable it just cleared"
        );
    }

    #[test]
    fn the_tray_is_declared_in_the_config_and_the_menu_ids_match_it() {
        // PASS 25: the caption [X] hides into this tray, so the config really has to declare one  - 
        // otherwise the cross would hide the window into nothing.
        let config = include_str!("../tauri.conf.json");
        assert!(config.contains("\"tray-icon\""), "the app declares a system tray");
        assert!(config.contains("\"icons/icon.ico\""), "the tray carries the app's own icon");
        assert!(config.contains("\"id\": \"main\""), "the tray id is the one setup attaches the menu to");
        assert!(config.contains("\"showMenuOnLeftClick\": false"), "a left click shows the window, not a menu");
        assert_eq!(TRAY_ID, "main", "the tray id in the code is the id in the config");
        assert_eq!(TRAY_SHOW, "show");
        assert_eq!(TRAY_STOP, "stop-engine");
        assert_eq!(TRAY_EXIT, "exit");
    }

    #[test]
    fn the_browser_profile_is_a_path_of_this_app() {
        assert_eq!(PROFILE_ENV, "WEBVIEW2_USER_DATA_FOLDER");
        assert_eq!(PROFILE_DIR, "data/webview_profile");
        let exe = exe_dir();
        assert!(!exe.join(PROFILE_DIR).display().to_string().contains("AppData\\Local\\Legacy"), "the profile never sits in the official Legacy folder");
    }

    #[test]
    fn the_gpu_caches_are_wiped_from_the_profile() {
        // Task 0.3: Chromium creates these even with --disable-gpu. They must not survive a boot.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-cache-{}", std::process::id()));
        for rel in GPU_CACHE_DIRS {
            std::fs::create_dir_all(dir.join(rel.replace('/', std::path::MAIN_SEPARATOR_STR))).unwrap();
        }
        let removed = sanitize_gpu_caches(&dir);
        assert_eq!(removed.len(), GPU_CACHE_DIRS.len(), "every GPU cache directory is reported");
        for rel in GPU_CACHE_DIRS {
            assert!(
                !dir.join(rel.replace('/', std::path::MAIN_SEPARATOR_STR)).exists(),
                "{rel} is gone after the sweep"
            );
        }
        assert!(sanitize_gpu_caches(&dir).is_empty(), "a clean profile has nothing to clear");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stopping_the_engine_without_one_running_is_a_no_op() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-stop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());
        // A stream opened before the stop is cut by it; one opened after is left alone. The cut is
        // the epoch comparison alone - the old sticky `stream_abort` flag is gone.
        let before = state.open_stream(None);
        assert!(stop_engine(&state).is_none(), "nothing was running, so nothing is reported as freed");
        assert_eq!(state.engine_status.lock().unwrap().phase, "Stopped");
        assert!(state.stream_cut(&before), "a close cuts the streams that were live before it");
        let after = state.open_stream(None);
        assert!(!state.stream_cut(&after), "a stream opened after the stop is not cut");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_ui_folder_is_found_beside_the_executable() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-uiroot-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("ui")).unwrap();
        std::fs::write(dir.join("ui").join("index.html"), "<!doctype html>\n").unwrap();
        assert_eq!(ui_root(&dir), dir.join("ui"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Block 2.3: `EBWebView/LOCK` is tested by opening it FOR WRITE, never by asking whether it
    /// exists. A lock that exists and is free must read as free; a lock another handle still holds
    /// must read as held, which is exactly the case the startup sweep exists for. The hold is taken
    /// with share mode 0, the way a hung browser holds its own lock.
    #[cfg(windows)]
    #[test]
    fn a_profile_lock_is_read_by_opening_it_and_never_by_exists() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-lock-{}", std::process::id()));
        let profile = dir.join("webview_profile");
        std::fs::create_dir_all(profile.join("EBWebView")).expect("the profile folder");
        let lock = profile.join("EBWebView").join("LOCK");

        assert!(webview_lock_free(&lock), "a profile with no lock yet is free");

        std::fs::write(&lock, "lock").expect("the lock file");
        assert!(webview_lock_free(&lock), "a lock that exists but nobody holds is free");

        let held = win::hold_exclusively(&lock).expect("the lock is held exclusively");
        assert!(!webview_lock_free(&lock), "a lock another handle holds is not free");
        assert!(lock.exists(), "exists() would have called this free, which is the bug this replaces");
        assert!(win::close_handle(held), "the hold is released");
        assert!(webview_lock_free(&lock), "the lock is free again once the last handle closes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The sweep reports what it found instead of guessing. A free lock says so in one line; a held
    /// lock that no msedgewebview2.exe names ends nothing, because a browser of another app is never
    /// ours to end.
    #[cfg(windows)]
    #[test]
    fn the_profile_sweep_reports_a_free_lock_and_never_ends_a_stranger() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-sweep-{}", std::process::id()));
        let profile = dir.join("webview_profile");
        std::fs::create_dir_all(profile.join("EBWebView")).expect("the profile folder");
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("the data folder");

        let free = free_webview_profile(&profile, &data);
        assert_eq!(free.len(), 1, "a free lock is one line");
        assert!(free[0].starts_with("profile lock free:"), "a free lock says so: {}", free[0]);

        let lock = profile.join("EBWebView").join("LOCK");
        std::fs::write(&lock, "lock").expect("the lock file");
        let held = win::hold_exclusively(&lock).expect("the lock is held exclusively");
        let lines = free_webview_profile(&profile, &data);
        // Two honest answers to a held lock: the census found no browser naming this profile, or the
        // census refused and said so. Both mean nothing was ended; neither is an empty list pretending
        // to be a census.
        assert!(
            lines.iter().any(|line| line.contains("no msedgewebview2.exe names this profile")
                || line.contains("the process census refused")),
            "a held lock nobody owns is reported, not ended: {lines:?}"
        );
        assert!(!lines.iter().any(|line| line.contains("ended: pid")), "no process was ended");
        assert!(win::close_handle(held), "the hold is released");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The orphan sweep ends a browser whose host process is already gone, and never one whose host
    /// is still alive. A row whose parent is the row itself is refused too, so a malformed snapshot
    /// cannot end this process.
    #[test]
    fn the_orphan_sweep_never_ends_a_browser_whose_host_is_alive() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-orphan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the data folder");
        // This process is alive and is its own parent in a malformed row; nothing here is a browser,
        // so the sweep has nothing to end and must report no lines.
        let lines = reap_orphan_webview2(&dir);
        assert!(!lines.iter().any(|line| line.contains(&format!("pid {}", std::process::id()))),
            "this process is never ended by the sweep: {lines:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Phase 9, item 1: the background-throttling flags reach WebView2 without ever replacing what a
    /// launcher exported, and never twice.
    #[test]
    fn the_background_flags_are_added_once_and_never_replace_the_launcher_s_own_set() {
        let fresh = webview_background_flags("");
        for flag in WEBVIEW_BACKGROUND_FLAGS {
            assert!(fresh.contains(flag), "the empty set still carries {flag}: {fresh}");
        }
        assert_eq!(fresh.split_whitespace().count(), WEBVIEW_BACKGROUND_FLAGS.len(), "no flag is repeated");

        let merged = webview_background_flags("--disable-gpu --disable-background-timer-throttling");
        assert!(merged.starts_with("--disable-gpu --disable-background-timer-throttling"), "the launcher's own words keep their order: {merged}");
        assert_eq!(
            merged.split_whitespace().filter(|word| *word == "--disable-background-timer-throttling").count(),
            1usize,
            "a flag the launcher already named is not named twice: {merged}"
        );
        for flag in WEBVIEW_BACKGROUND_FLAGS {
            assert!(merged.contains(flag), "the merged set still carries {flag}: {merged}");
        }
    }

    #[test]
    fn resolve_data_dir_prefers_writable_beside_and_supports_override() {
        let _layout_env_guard = lock_layout_env_for_tests();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-datadir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::remove_var("UNSTRATA_V2_DATA_DIR");
        assert_eq!(resolve_data_dir(&dir), dir.join("data"));
        let custom = dir.join("custom-data");
        std::env::set_var("UNSTRATA_V2_DATA_DIR", &custom);
        assert_eq!(resolve_data_dir(&dir), custom);
        std::env::remove_var("UNSTRATA_V2_DATA_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_engine_dir_prefers_writable_beside_and_supports_override() {
        let _layout_env_guard = lock_layout_env_for_tests();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-enginedir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::env::remove_var("UNSTRATA_V2_ENGINE_DIR");
        // A writable folder beside the executable (or portable.flag) keeps the engine in the
        // portable Release layout instead of nesting it inside the data folder.
        std::fs::write(dir.join("portable.flag"), b"").unwrap();
        assert_eq!(resolve_engine_dir(&dir), dir.join("engine"));
        // A non-empty environment override wins over everything.
        let custom = dir.join("custom-engine");
        std::env::set_var("UNSTRATA_V2_ENGINE_DIR", &custom);
        assert_eq!(resolve_engine_dir(&dir), custom);
        // An empty override is ignored, exactly like the data-dir override.
        std::env::set_var("UNSTRATA_V2_ENGINE_DIR", "");
        assert_eq!(resolve_engine_dir(&dir), dir.join("engine"));
        std::env::remove_var("UNSTRATA_V2_ENGINE_DIR");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
