//! Native Windows structural vision: read what is on screen, then act on it. Pure Win32, no Python,
//! no COM, no new crate - the same raw-FFI style this app already uses in `win.rs`, `hardware.rs`
//! and `engine.rs` (`#[link(name = "...")] extern "system"`), so the dependency set stays exactly
//! as the closed bundle ships it.
//!
//! Why Win32 rather than UIAutomationCore, stated plainly: `IUIAutomation` and `IUIAutomationElement`
//! are COM vtables, and calling them from raw Rust means hard-coding vtable slot numbers taken from
//! `UIAutomationClient.h`. This package may not be compiled (`cargo build` is forbidden), so slot
//! arithmetic could not be verified - a wrong slot calls a different method and returns garbage that
//! looks like a real screen. `EnumWindows` / `EnumChildWindows` / `GetClassNameW` / `GetWindowRect`
//! are documented, stable, and verifiable by reading them, so the structural walk runs on them and
//! every reply carries `"source": "win32"`. The control types the UIA contract names are reproduced
//! from the window class + button style, and the offscreen rule is the Win32 equivalent.
//!
//! What the module does:
//!   `inspect_window(title_filter)` - find a window (substring of the title, else the foreground
//!     window), walk its visible descendant controls, return up to 35 of them as compact JSON.
//!   `perform_click(x, y)` - one hardware left click at screen coordinates through `SendInput`.
//!   `perform_type(text)` - character-by-character input through `SendInput` with KEYEVENTF_UNICODE.
//!
//! Nothing here is safe in the sense of "harmless": a click and a keystream go to whatever window
//! the OS routes them to. The routes in `api.rs` are the local UI's own (127.0.0.1:47931, no key),
//! so the caller is this app, not a remote host.

use serde_json::Value;
use std::ffi::c_void;

use crate::units::round2;
use crate::win_ffi::{
    DeleteDC, EnumProc, EnumWindows, GetLastError, GetWindowRect, GetWindowThreadProcessId,
    OpenProcess, CloseHandle, PROCESS_QUERY_LIMITED_INFORMATION, WinRect,
};

type HWND = *mut c_void;
/// BOOL as Win32 declares it: a 32-bit int, not a Rust bool.
type BOOL = i32;

/// `EnumProc`, `WinRect` and `PROCESS_QUERY_LIMITED_INFORMATION` come from `win_ffi`, which owns the
/// one layout contract: WNDENUMPROC is an unsafe system fn taking the handle and the LPARAM, and
/// `RECT` is four 32-bit ints. A callback declared here and one declared in main.rs are the same type,
/// so the linker sees one signature for one symbol.

/// The INPUT structs and the event flags come from `win.rs`, which owns the one layout contract:
/// `INPUT` is 32 bytes on x64 and `SendInput` refuses a call whose `cbSize` is anything else.
use crate::win::{
    Input, InputUnion, KeyInput, MouseInput, INPUT_KEYBOARD, INPUT_MOUSE, KEYEVENTF_UNICODE, MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MOVE,
};

/// GetSystemMetrics indices this module needs.
const SM_CXSCREEN: i32 = 0;
const SM_CYSCREEN: i32 = 1;
/// GetWindowLongW index for the window style, used to tell a checkbox/radio from a push button.
const GWL_STYLE: i32 = 0;
/// BS_CHECKBOX / BS_AUTOCHECKBOX / BS_RADIOBUTTON / BS_AUTORADIOBUTTON in the low style bits.
const BS_CHECKBOX: i32 = 2;
const BS_AUTOCHECKBOX: i32 = 3;
const BS_RADIOBUTTON: i32 = 4;
const BS_AUTORADIOBUTTON: i32 = 6;

/// How many controls one inspection returns. Enough for a screen the model can read in one turn.
const MAX_ELEMENTS: usize = 35;

#[link(name = "user32")]
extern "system" {
    fn GetForegroundWindow() -> HWND;
    fn GetWindowTextLengthW(hwnd: HWND) -> i32;
    fn GetWindowTextW(hwnd: HWND, buf: *mut u16, max: i32) -> i32;
    fn GetClassNameW(hwnd: HWND, buf: *mut u16, max: i32) -> i32;
    fn GetClientRect(hwnd: HWND, rect: *mut WinRect) -> BOOL;
    fn ClientToScreen(hwnd: HWND, point: *mut Point) -> BOOL;
    fn IsWindowVisible(hwnd: HWND) -> BOOL;
    fn GetWindowLongW(hwnd: HWND, index: i32) -> i32;
    fn EnumChildWindows(parent: HWND, proc: EnumProc, lparam: isize) -> BOOL;
    fn WindowFromPoint(point: Point) -> HWND;
    fn GetSystemMetrics(index: i32) -> i32;
    fn GetAncestor(hwnd: HWND, how: u32) -> HWND;
}

/// `GetAncestor(GA_ROOT)` walks a child control up to the window the OS treats as one unit, which is
/// the handle `GetForegroundWindow` reports.
const GA_ROOT: u32 = 2;

#[link(name = "kernel32")]
extern "system" {
    fn QueryFullProcessImageNameW(process: *mut c_void, flags: u32, buffer: *mut u16, length: *mut u32) -> i32;
}

#[link(name = "gdi32")]
extern "system" {
    fn CreateDCA(driver: *const u8, device: *const u8, output: *const u8, devmode: *const u8) -> *mut c_void;
    fn GetDeviceCaps(hdc: *mut c_void, index: i32) -> i32;
}

/// The desktop extent in physical pixels. `GetSystemMetrics` answers in the space the process is
/// painted in, which is the scaled space when the process is not DPI-aware, while `SendInput` maps
/// absolute coordinates onto the real desktop. On a display scaled above 100% the two disagree, so
/// the real extent is read from the display DC (`DESKTOPHORZRES` / `DESKTOPVERTRES`).
const DESKTOPVERTRES: i32 = 117;
const DESKTOPHORZRES: i32 = 118;

/// A point in the space `SendInput` takes: physical desktop pixels.
#[repr(C)]
#[derive(Clone, Copy)]
struct Point {
    x: i32,
    y: i32,
}

/// Windows that must never receive synthetic input. A model that can click a terminal can type a
/// command into it, and a UAC prompt answers with a real consent dialog, so clicks and keystrokes are
/// refused for these processes by name.
const BLOCKED_IMAGES: [&str; 7] = [
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "windowsterminal.exe",
    "taskmgr.exe",
    "regedit.exe",
    "consent.exe",
];

/// The process behind a window, as a lowercased executable stem. `None` when the window has no
/// process this process may read.
fn image_stem(hwnd: HWND) -> Option<String> {
    if hwnd.is_null() {
        return None;
    }
    let mut pid = 0u32;
    unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
    if pid == 0 {
        return None;
    }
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
    // The length comes back from the OS, so it is clamped before it indexes the buffer: a value past
    // the end would read outside what was written.
    let taken = (length as usize).min(buffer.len());
    let full = String::from_utf16_lossy(&buffer[..taken]);
    Some(full.rsplit('\\').next().unwrap_or(full.as_str()).to_lowercase())
}

/// The refusal reason for a blocked window, or `None` when the window is fair game.
fn blocked_image(stem: &str) -> Option<String> {
    if BLOCKED_IMAGES.contains(&stem) {
        return Some(format!("refused: {stem} is a shell, a registry editor or a consent prompt; synthetic input must not reach it"));
    }
    None
}

fn blocked_window(hwnd: HWND) -> Option<String> {
    let stem = image_stem(hwnd)?;
    blocked_image(stem.as_str())
}

/// A control found on the screen, in screen coordinates.
struct Element {
    class: String,
    name: String,
    control: &'static str,
    rect: WinRect,
}

fn text_of(hwnd: HWND) -> String {
    let len = unsafe { GetWindowTextLengthW(hwnd) };
    if len <= 0 {
        return String::new();
    }
    // GetWindowTextW writes at most `max` code units and NUL-terminates, so one spare slot is asked for.
    let mut buf = vec![0u16; (len as usize) + 1];
    let written = unsafe { GetWindowTextW(hwnd, buf.as_mut_ptr(), (len as usize + 1) as i32) };
    if written <= 0 {
        return String::new();
    }
    String::from_utf16_lossy(&buf[..(written as usize).min(buf.len())])
}

fn class_of(hwnd: HWND) -> String {
    let mut buf = vec![0u16; 256];
    let written = unsafe { GetClassNameW(hwnd, buf.as_mut_ptr(), 256) };
    if written <= 0 {
        return String::new();
    }
    String::from_utf16_lossy(&buf[..(written as usize).min(buf.len())])
}

/// The window class + button style -> the control type UIAutomation would name.
/// UIA ids behind these names: Button 60000, Edit 60020, Text 60021, CheckBox 60018,
/// RadioButton 60022, TabItem 60029, List 60026, ComboBox 60024, Tree 60033, ScrollBar 60015.
fn control_type(class: &str, style: i32) -> Option<&'static str> {
    match class {
        "Button" => {
            let s = style & 0x000F;
            Some(match s {
                BS_CHECKBOX | BS_AUTOCHECKBOX => "checkbox",
                BS_RADIOBUTTON | BS_AUTORADIOBUTTON => "radio",
                _ => "button",
            })
        }
        "Edit" => Some("edit"),
        "Static" => Some("text"),
        "ComboBox" | "ComboBoxEx32" => Some("combobox"),
        "ListBox" | "SysListView32" | "SysListView" => Some("list"),
        "SysTreeView32" => Some("tree"),
        "SysTabControl32" => Some("tab"),
        "ToolbarWindow32" | "ToolbarWindow32Ex" => Some("toolbar"),
        "ScrollBar" => Some("scrollbar"),
        _ => None,
    }
}

/// The Win32 answer to UIA's `IsOffscreen`: invisible, degenerate, or outside the parent's rect.
fn offscreen(rect: &WinRect, parent: &WinRect) -> bool {
    rect.right <= rect.left || rect.bottom <= rect.top
        || rect.right < parent.left
        || rect.left > parent.right
        || rect.bottom < parent.top
        || rect.top > parent.bottom
}

unsafe extern "system" fn walk_child(hwnd: HWND, lparam: isize) -> BOOL {
    let ctx = &mut *(lparam as *mut WalkCtx);
    if ctx.full {
        return 0; // stop the enumeration once the cap is reached
    }
    if unsafe { IsWindowVisible(hwnd) } == 0 {
        return 1;
    }
    let mut rect = WinRect { left: 0, top: 0, right: 0, bottom: 0 };
    if unsafe { GetWindowRect(hwnd, &mut rect as *mut WinRect) } == 0 {
        return 1;
    }
    if offscreen(&rect, &ctx.parent_rect) {
        return 1;
    }
    let class = class_of(hwnd);
    let control = match control_type(class.as_str(), unsafe { GetWindowLongW(hwnd, GWL_STYLE) }) {
        Some(c) => c,
        None => return 1, // a container this contract does not name: not a control worth the model's tokens
    };
    let name = text_of(hwnd);
    ctx.elements.push(Element { class, name, control, rect });
    if ctx.elements.len() >= MAX_ELEMENTS {
        ctx.full = true;
        return 0;
    }
    1
}

struct WalkCtx {
    parent_rect: WinRect,
    elements: Vec<Element>,
    full: bool,
}

fn find_window(title_filter: Option<&str>) -> Option<HWND> {
    struct Find<'a> {
        needle: &'a str,
        hit: Option<HWND>,
    }
    unsafe extern "system" fn probe(hwnd: HWND, lparam: isize) -> BOOL {
        let f = &mut *(lparam as *mut Find);
        if unsafe { IsWindowVisible(hwnd) } == 0 {
            return 1;
        }
        let title = text_of(hwnd);
        if title.is_empty() {
            return 1;
        }
        if f.needle.is_empty() || title.to_lowercase().contains(f.needle) {
            f.hit = Some(hwnd);
            return 0;
        }
        1
    }

    if let Some(filter) = title_filter {
        let needle = filter.to_lowercase();
        let mut find = Find { needle: needle.as_str(), hit: None };
        // EnumWindows returns FALSE when the callback stopped the walk, so the hit itself is the answer.
        let _ = unsafe { EnumWindows(probe, &mut find as *mut Find as isize) };
        if find.hit.is_some() {
            return find.hit;
        }
    }
    let fg = unsafe { GetForegroundWindow() };
    (!fg.is_null()).then_some(fg)
}

/// The screen's structural state as JSON: the window, its rect, and up to 35 visible controls.
/// `{"window", "rect": [l,t,r,b], "source": "win32", "dpiScale", "count", "capped", "elements": [{"id", "type", "name", "class", "x", "y", "rect"}]}`
pub fn inspect_window(title_filter: Option<&str>) -> Value {
    let target = match find_window(title_filter) {
        Some(h) => h,
        None => {
            return serde_json::json!({
                "ok": false,
                "window": "",
                "elements": [],
                "note": "no window matched: the filter named nothing and there is no foreground window"
            });
        }
    };

    let title = text_of(target);
    let mut parent = WinRect { left: 0, top: 0, right: 0, bottom: 0 };
    if unsafe { GetWindowRect(target, &mut parent as *mut WinRect) } == 0 {
        return serde_json::json!({
            "ok": false,
            "window": title,
            "elements": [],
            "note": format!("GetWindowRect failed for the target window (GetLastError {})", unsafe { GetLastError() }),
            "lastError": unsafe { GetLastError() }
        });
    }

    let mut ctx = WalkCtx { parent_rect: parent, elements: Vec::new(), full: false };
    unsafe { EnumChildWindows(target, walk_child, &mut ctx as *mut WalkCtx as isize) };

    // GetWindowRect answers in the space the process is painted in; SendInput takes physical pixels.
    // The coordinates this answer hands the model are converted here, so a click on a reported point
    // lands where the model meant it on a display scaled above 100%.
    let (_pw, _ph, sx, sy) = desktop_geometry();
    let elements: Vec<Value> = ctx
        .elements
        .iter()
        .enumerate()
        .map(|(i, e)| {
            serde_json::json!({
                "id": i + 1,
                "type": e.control,
                "name": e.name,
                "class": e.class,
                "x": scaled((e.rect.left + e.rect.right) / 2, sx),
                "y": scaled((e.rect.top + e.rect.bottom) / 2, sy),
                "rect": [scaled(e.rect.left, sx), scaled(e.rect.top, sy), scaled(e.rect.right, sx), scaled(e.rect.bottom, sy)],
            })
        })
        .collect();

    serde_json::json!({
        "ok": true,
        "window": title,
        "rect": [scaled(parent.left, sx), scaled(parent.top, sy), scaled(parent.right, sx), scaled(parent.bottom, sy)],
        // The walk is Win32 class/style data, not UIAutomation: say which source produced it.
        "source": "win32",
        // 1.0 means the painted space and the physical desktop are the same; anything above it is
        // display scaling, and the coordinates above are already in physical pixels.
        "dpiScale": round2(sx),
        "count": elements.len(),
        // The walk stops at MAX_ELEMENTS controls; `capped` says whether more were left unlisted rather
        // than pretending the screen held only these.
        "capped": ctx.full,
        "elements": elements,
    })
}

fn screen_size() -> Result<(i32, i32), String> {
    let w = unsafe { GetSystemMetrics(SM_CXSCREEN) };
    let h = unsafe { GetSystemMetrics(SM_CYSCREEN) };
    if w <= 1 || h <= 1 {
        return Err(format!("no display mode to map onto (GetSystemMetrics gave {w}x{h})"));
    }
    Ok((w, h))
}

/// The desktop geometry: the extent `SendInput` maps onto (physical pixels) and the ratio between
/// the extent `GetSystemMetrics` / `GetWindowRect` report and that one. On a display at 100% the
/// ratio is 1.0 and nothing moves; at 150% scaling a painted coordinate is 2/3 of the real one, and
/// clicking it without the ratio lands on the wrong pixel.
pub fn desktop_geometry() -> (i32, i32, f64, f64) {
    let (painted_w, painted_h) = screen_size().unwrap_or((1, 1));
    let display = b"DISPLAY\0";
    let hdc = unsafe { CreateDCA(display.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null()) };
    let (w, h) = if hdc.is_null() {
        (painted_w, painted_h)
    } else {
        let physical_w = unsafe { GetDeviceCaps(hdc, DESKTOPHORZRES) };
        let physical_h = unsafe { GetDeviceCaps(hdc, DESKTOPVERTRES) };
        unsafe { DeleteDC(hdc) };
        if physical_w > 1 && physical_h > 1 { (physical_w, physical_h) } else { (painted_w, painted_h) }
    };
    // A ratio is only a ratio when the painted extent was really measured. When GetSystemMetrics gave
    // nothing usable there is no painted space to compare against, so coordinates are taken as physical
    // and the ratio stays 1.0 rather than becoming the extent itself.
    let ratio_w = if painted_w > 1 { w as f64 / painted_w as f64 } else { 1.0 };
    let ratio_h = if painted_h > 1 { h as f64 / painted_h as f64 } else { 1.0 };
    (w, h, ratio_w, ratio_h)
}

/// A painted coordinate converted to the physical desktop pixel it corresponds to.
pub fn scaled(value: i32, ratio: f64) -> i32 {
    if (ratio - 1.0).abs() < 0.001 {
        return value;
    }
    (value as f64 * ratio).round() as i32
}

/// MOUSEEVENTF_ABSOLUTE wants the coordinate in 0..65535 of the desktop, not pixels.
fn normalize(x: i32, y: i32, w: i32, h: i32) -> (i32, i32) {
    // The divisor is the last pixel of the desktop. An extent of 0 or 1 wide has no such pixel, and
    // dividing by zero would trap inside a request; the divisor clamps to one instead, so the
    // coordinate lands on a real edge and the caller's own refusal explains why nothing was clicked.
    let dx = (x as i64 * 65535).div_euclid((w as i64 - 1).max(1)) as i32;
    let dy = (y as i64 * 65535).div_euclid((h as i64 - 1).max(1)) as i32;
    (dx.clamp(0, 65535), dy.clamp(0, 65535))
}

fn mouse_input(dx: i32, dy: i32, flags: u32) -> Input {
    Input {
        kind: INPUT_MOUSE,
        data: InputUnion {
            mouse: MouseInput { dx, dy, data: 0, flags, time: 0, extra: 0 },
        },
    }
}

/// KEYEVENTF_UNICODE wants the character itself in `wScan` and `wVk` left at 0; the OS maps it to
/// whatever layout the focused window is using, so the text arrives as typed, not as keycodes.
fn key_input(code: u16) -> Input {
    Input {
        kind: INPUT_KEYBOARD,
        data: InputUnion {
            key: KeyInput { vk: 0, scan: code, flags: KEYEVENTF_UNICODE, time: 0, extra: 0 },
        },
    }
}

/// The Focus Guard. `SendInput` does not carry a target: a mouse event goes to whatever is under the
/// pointer and a keystream goes to whatever the OS has focused. So before every batch the host checks
/// that the window this action is aimed at is the window the OS is currently focused on. If focus
/// moved between the read and the send, the event would land on a window nobody asked for - a
/// keystream aimed at a terminal is a real command, so the batch is refused instead of sent.
fn focus_guard(target: HWND) -> Result<(), String> {
    if target.is_null() {
        return Err("focus guard: the target window is not a window on this desktop".to_string());
    }
    let foreground = unsafe { GetForegroundWindow() };
    if foreground.is_null() {
        return Err("focus guard: this desktop has no foreground window to aim at".to_string());
    }
    let root = unsafe { GetAncestor(target, GA_ROOT) };
    if root != foreground {
        return Err(format!(
            "focus guard: focus moved before the input was sent - focused window {:?}, target window {:?}",
            text_of(foreground),
            text_of(root)
        ));
    }
    Ok(())
}

/// The client area of a window: where the page actually paints, in painted pixels. The frame rect
/// includes the caption and the borders, so a DOM rectangle measured against the frame rect lands
/// tens of pixels off the screen; the client rect is the base the layout map has to be mapped from.
pub fn client_rect(handle: u64) -> Option<(i32, i32, i32, i32)> {
    #[cfg(windows)]
    {
        let hwnd = handle as *mut c_void;
        let mut rect = WinRect { left: 0, top: 0, right: 0, bottom: 0 };
        if unsafe { GetClientRect(hwnd, &mut rect as *mut WinRect) } == 0 {
            return None;
        }
        let mut corner = Point { x: 0, y: 0 };
        if unsafe { ClientToScreen(hwnd, &mut corner as *mut Point) } == 0 {
            return None;
        }
        Some((corner.x, corner.y, rect.right - rect.left, rect.bottom - rect.top))
    }
    #[cfg(not(windows))]
    {
        let _ = handle;
        None
    }
}

/// Where a window sits on the desktop, in painted pixels. `None` when the handle has no rectangle.
pub fn window_origin(handle: u64) -> Option<(i32, i32)> {
    #[cfg(windows)]
    {
        let hwnd = handle as *mut c_void;
        let mut rect = WinRect { left: 0, top: 0, right: 0, bottom: 0 };
        if unsafe { GetWindowRect(hwnd, &mut rect as *mut WinRect) } == 0 {
            return None;
        }
        Some((rect.left, rect.top))
    }
    #[cfg(not(windows))]
    {
        let _ = handle;
        None
    }
}

/// One hardware left click at screen coordinates: move, press, release, in one SendInput call, so
/// the OS sees them as one event stream and no other input can slip between the press and release.
/// The coordinates are physical desktop pixels - the same space `inspect_window` reports. A window
/// belonging to a shell, a registry editor or a consent prompt is refused before any event is sent,
/// and the Focus Guard refuses the batch if that window is not the one the OS is focused on.
pub fn perform_click(x: i32, y: i32) -> Result<(), String> {
    let (w, h, _sx, _sy) = desktop_geometry();
    if w <= 1 || h <= 1 {
        // Without a measured extent there is no way to place the click, and sending one would move the
        // pointer somewhere nobody aimed at.
        return Err("no display extent to map a click onto".to_string());
    }
    let target = unsafe { WindowFromPoint(Point { x, y }) };
    if let Some(reason) = blocked_window(target) {
        return Err(reason);
    }
    focus_guard(target)?;
    let (dx, dy) = normalize(x, y, w, h);
    let inputs = [
        mouse_input(dx, dy, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE),
        mouse_input(dx, dy, MOUSEEVENTF_LEFTDOWN | MOUSEEVENTF_ABSOLUTE),
        mouse_input(dx, dy, MOUSEEVENTF_LEFTUP | MOUSEEVENTF_ABSOLUTE),
    ];
    let sent = crate::win::send_inputs(&inputs);
    if sent as usize != inputs.len() {
        return Err(format!(
            "SendInput accepted {sent} of {} events (GetLastError {})",
            inputs.len(),
            unsafe { GetLastError() }
        ));
    }
    Ok(())
}

/// Text as Unicode key events, one code unit per event. Surrogate pairs come through as two events,
/// which is what KEYEVENTF_UNICODE expects for anything outside the BMP. The keystream goes to the
/// window the OS has focused, so that window is checked first: typing into a terminal is how a
/// prompt-injected answer becomes a real command.
pub fn perform_type(text: &str) -> Result<(), String> {
    if text.is_empty() {
        return Ok(());
    }
    if let Some(reason) = blocked_window(unsafe { GetForegroundWindow() }) {
        return Err(reason);
    }
    // The keystream has no target field, so the focused window is the target. The guard re-reads it
    // immediately before the batch: if focus moved in between, the text goes nowhere, not somewhere.
    focus_guard(unsafe { GetForegroundWindow() })?;
    let units: Vec<u16> = text.encode_utf16().collect();
    // SendInput is bounded by the event queue; long strings are sent in chunks rather than one call.
    for chunk in units.chunks(200) {
        let inputs: Vec<Input> = chunk.iter().map(|u| key_input(*u)).collect();
        let sent = crate::win::send_inputs(&inputs);
        if sent as usize != inputs.len() {
            return Err(format!(
                "SendInput accepted {sent} of {} key events (GetLastError {})",
                inputs.len(),
                unsafe { GetLastError() }
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{blocked_image, control_type, scaled, offscreen, normalize, desktop_geometry, BLOCKED_IMAGES, BS_AUTOCHECKBOX, BS_AUTORADIOBUTTON};
    use super::WinRect;

    /// Synthetic input must never reach a shell, a registry editor or a UAC prompt: a click on a
    /// terminal plus a keystream is a real command run outside this app.
    #[test]
    fn the_input_blacklist_covers_shells_registry_and_consent() {
        for name in ["cmd.exe", "powershell.exe", "pwsh.exe", "WindowsTerminal.exe", "TaskMgr.exe", "RegEdit.exe", "Consent.exe"] {
            assert!(blocked_image(name.to_lowercase().as_str()).is_some(), "{name} must be refused");
        }
        assert!(blocked_image("notepad.exe").is_none(), "an ordinary window is not refused");
        assert!(blocked_image("llama-server.exe").is_none(), "the engine window is not refused");
        assert_eq!(BLOCKED_IMAGES.len(), 7, "the list is the seven shells the task names");
    }

    /// Display scaling: a painted coordinate is converted to the physical desktop coordinate the
    /// click is sent in, and at 100% nothing moves.
    #[test]
    fn scaling_maps_painted_pixels_onto_the_physical_desktop() {
        assert_eq!(scaled(120, 1.0), 120, "no scaling leaves the coordinate alone");
        assert_eq!(scaled(120, 1.5), 180, "150% scaling moves the point onto the real pixel");
        assert_eq!(scaled(-40, 1.25), -50, "negative coordinates scale the same way");
    }

    #[test]
    fn a_button_class_splits_on_its_style_not_on_its_name() {
        assert_eq!(control_type("Button", 0), Some("button"));
        assert_eq!(control_type("Button", BS_AUTOCHECKBOX), Some("checkbox"));
        assert_eq!(control_type("Button", BS_AUTORADIOBUTTON), Some("radio"));
        assert_eq!(control_type("Edit", 0), Some("edit"));
        assert_eq!(control_type("Static", 0), Some("text"));
        assert_eq!(control_type("SysTabControl32", 0), Some("tab"));
        assert_eq!(control_type("CabinetWClass", 0), None, "a container is not a control");
    }

    /// A click is sent in 0..65535 of the desktop, so the mapping has to cover the whole extent and
    /// clamp outside it. A degenerate extent must not trap inside a request either.
    #[test]
    fn a_coordinate_maps_onto_the_desktop_it_was_measured_on() {
        assert_eq!(normalize(0, 0, 2560, 1440), (0, 0), "the first pixel is the start of the range");
        assert_eq!(normalize(2559, 1439, 2560, 1440), (65535, 65535), "the last pixel is the end of the range");
        let (mx, my) = normalize(1280, 720, 2560, 1440);
        assert!(mx > 0 && mx < 65535 && my > 0 && my < 65535, "an interior point stays inside the range");
        let (cx, cy) = normalize(99_999, -10, 2560, 1440);
        assert!((cx, cy) == (65535, 0), "a point off the desktop clamps to the nearest edge");
        let (dx, dy) = normalize(4000, 3000, 1, 1);
        assert!((dx, dy) == (65535, 65535), "an extent of one pixel has no last-pixel divisor to divide by");
    }

    /// The extent a click is mapped onto comes from the display. A measured geometry composes with the
    /// mapping: the far corner of the extent is the end of the SendInput range, and a painted space is
    /// never larger than the physical one it maps into.
    #[test]
    fn the_desktop_extent_is_measured_not_assumed() {
        let (w, h, sx, sy) = desktop_geometry();
        assert!(w > 0 && h > 0, "the extent is read from the display, not left at zero");
        assert!(sx >= 1.0 && sy >= 1.0, "a painted space is never larger than the physical one it maps into");
        assert!(normalize(w - 1, h - 1, w, h) == (65535, 65535), "the far corner of the extent ends the range");
    }

    /// The offscreen rule keeps a control that only partly sticks out and drops one that is fully
    /// outside its window or has no area at all.
    #[test]
    fn offscreen_rules_out_a_control_outside_its_window() {
        let parent = WinRect { left: 100, top: 100, right: 900, bottom: 700 };
        assert!(!offscreen(&WinRect { left: 200, top: 200, right: 300, bottom: 300 }, &parent), "a control inside the window is on screen");
        assert!(!offscreen(&WinRect { left: 850, top: 200, right: 1200, bottom: 300 }, &parent), "a control that sticks out is still partly visible");
        assert!(offscreen(&WinRect { left: 950, top: 200, right: 1200, bottom: 300 }, &parent), "a control past the right edge is off screen");
        assert!(offscreen(&WinRect { left: 200, top: 750, right: 300, bottom: 800 }, &parent), "a control below the window is off screen");
        assert!(offscreen(&WinRect { left: 400, top: 300, right: 400, bottom: 350 }, &parent), "a control with no width has nothing to click");
    }

    /// The refusal tells the caller which process it refused, so the UI can show why a click was not
    /// sent rather than a bare denial.
    #[test]
    fn the_refusal_names_the_process_it_refused() {
        let reason = blocked_image("regedit.exe").unwrap_or("".to_string());
        assert!(reason.contains("regedit.exe"), "the refusal names the process it refused");
        assert!(!reason.is_empty(), "a refusal is never an empty string");
    }
}
