//! The MSAA window-message layer (Phase 6B): the desktop as a bounded tree of windows and the child
//! windows under them, read through the Win32 calls this crate already links. WHY these calls and not
//! UIAutomation's own object model: reaching that COM surface means IDispatch marshalling, which this
//! policy build does not link; what sits underneath that marshalling is exactly this layer - MSAA hands
//! out a window handle, WM_* messages walk its children, and the class name plus button style are what
//! UIA's control types are named from (desktop_vision.rs maps those to the UIA ids it documents). The
//! honest limit this file records: a WebView2 or Chrome window exposes its tree through UIA only, so
//! observed here it is one window with no child controls; classic Win32 windows show their real children.
//! Nothing in this file sends input - guard.rs decides whether an act may run at all, and desktop_vision.rs
//! owns the SendInput primitives.

use std::ffi::c_void;
use crate::win_ffi::{EnumProc, EnumWindows, GetWindowRect, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, WinRect};

/// A window handle as Win32 spells it: a pointer-sized opaque value.
type HWND = *mut c_void;
/// BOOL as Win32 declares it: a 32-bit int, not a Rust bool.
/// BOOL as Win32 declares it: a 32-bit int, not a Rust bool.
type BOOL = i32;
/// The shape of the message sender once its address is found at runtime: seven plain Win32 arguments,
/// returning a Win32 BOOL.
type SendMsg = unsafe fn(HWND, u32, usize, isize, u32, u32, *mut isize) -> i32;

/// How deep the child-window walk goes. Deeper than this the tree is a wall of containers and the
/// model spends its window on brackets instead of facts.
pub const OBSERVE_MAX_DEPTH: usize = 6usize;
/// The whole-tree element budget; guard.rs and the route both pass this number down.
pub const OBSERVE_MAX_ELEMENTS: usize = 150usize;
/// Top-level windows one observe call may describe.
pub const WINDOW_CAP: usize = 24usize;
/// Children one window may hand back before its own element budget is spent.
pub const CHILDREN_VISITED: usize = 400usize;
pub const TITLE_CAP_CHARS: usize = 96usize;
pub const NAME_CAP_CHARS: usize = 64usize;
/// The one budget every handle call gets, in milliseconds: a window whose deferral never answers must
/// cost this much and nothing more, so a stuck app cannot freeze the observe reply.
pub const MSAA_CALL_TIMEOUT_MS: u32 = 5000u32;

#[link(name = "user32")]
extern "system" {
    fn EnumChildWindows(parent: HWND, proc_: EnumProc, lparam: isize) -> BOOL;
    fn GetClassNameW(hwnd: HWND, buf: *mut u16, max: i32) -> i32;
    fn IsWindowVisible(hwnd: HWND) -> BOOL;

}

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcessId() -> u32;
    fn QueryFullProcessImageNameW(process: *mut c_void, flags: u32, buffer: *mut u16, length: *mut u32) -> i32;
}

/// A control the tree found: its class name is what UIA names the control from, so it doubles as the
/// label; `name` is whatever text the window carries. Depth 1 is a direct child of the window.
#[derive(Clone)]
pub struct ElementFact {
    pub label: String,
    pub name: String,
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
    pub depth: usize,
    pub source: String,
}

/// One window the census described, with its controls flattened into `elements`. `hwnd` is the handle as
/// an integer and is valid only on the thread that made it: nothing here keeps one across a task boundary,
/// which is why `act` re-walks the desktop instead of trusting a handle from an earlier reply.
#[derive(Clone)]
pub struct WindowFact {
    pub hwnd: usize,
    pub title: String,
    pub image: String,
    pub pid: u32,
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
    pub elements: Vec<ElementFact>,
}

/// Text clipped to a cap, so one app with a megabyte-long title cannot spend the reply on itself.
pub fn clip_text(text: &str, cap: usize) -> String {
    if text.chars().count() <= cap {
        return text.to_string();
    }
    let mut kept = String::new();
    for ch in text.chars().take(cap) {
        kept.push(ch);
    }
    kept
}

/// One element as the tree spells it: `[e7] Button "Run" @ 412,180 24x22`.
pub fn element_line(number: usize, fact: &ElementFact) -> String {
    let width = (fact.right - fact.left).max(0);
    let height = (fact.bottom - fact.top).max(0);
    let label = clip_text(fact.label.as_str(), NAME_CAP_CHARS);
    let name = clip_text(fact.name.as_str(), NAME_CAP_CHARS);
    let x_left = fact.left;
    let y_top = fact.top;
    format!("[e{number}] {label} \"{name}\" @ {x_left},{y_top} {width}x{height}")
}

/// The whole tree as lines, one per window: `[w1] "Visual Studio Code" image=code.exe pid=4242
/// rect=[0,0,800,600] -> [e1] Button "Run" @ ..., [e2] Edit "Terminal" value="..."`. Element numbers
/// continue across windows so a handle names exactly one element for the whole reply.
pub fn tree_lines(windows: &[WindowFact], max_elements: usize, max_depth: usize) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut used = 0usize;
    let mut number = 1usize;
    for (index, window) in windows.iter().enumerate() {
        let mut parts: Vec<String> = Vec::new();
        for fact in window.elements.iter() {
            if fact.depth > max_depth || used >= max_elements {
                continue;
            }
            used += 1usize;
            parts.push(element_line(number, fact));
            number += 1usize;
        }
        let joined = parts.join(", ");
        let arrow: String = if parts.is_empty() { "(no controls this layer can see)".to_string() } else { format!("-> {joined}") };
        lines.push(window_line(index + 1usize, window, arrow.as_str()));
    }
    lines
}

/// One window line of the tree, with the arrow part already built.
fn window_line(number: usize, window: &WindowFact, arrow: &str) -> String {
    let title = clip_text(window.title.as_str(), TITLE_CAP_CHARS);
    let image = window.image.clone();
    let pid = window.pid;
    let l0 = window.left;
    let t0 = window.top;
    let r0 = window.right;
    let b0 = window.bottom;
    format!("[w{number}] \"{title}\" image={image} pid={pid} rect=[{l0},{t0},{r0},{b0}] {arrow}")
}

/// The same tree as structured rows, with the handle numbers `tree_lines` just printed, so a model can
/// act on `[e7]` and the reply can name it in prose without a second numbering scheme.
pub fn json_rows(windows: &[WindowFact], max_elements: usize, max_depth: usize) -> Vec<serde_json::Value> {
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut used = 0usize;
    let mut number = 1usize;
    for (index, window) in windows.iter().enumerate() {
        let mut elements: Vec<serde_json::Value> = Vec::new();
        for fact in window.elements.iter() {
            if fact.depth > max_depth || used >= max_elements {
                continue;
            }
            used += 1usize;
            let handle = format!("e{number}");
            number += 1usize;
            elements.push(serde_json::json!({
                "handle": handle,
                "type": fact.label,
                "name": clip_text(fact.name.as_str(), NAME_CAP_CHARS),
                "class": fact.label,
                "depth": fact.depth,
                "source": fact.source,
                "x": fact.left,
                "y": fact.top,
                "rect": serde_json::json!([fact.left, fact.top, fact.right, fact.bottom]),
            }));
        }
        rows.push(serde_json::json!({
            "handle": format!("w{0}", index + 1usize),
            "title": clip_text(window.title.as_str(), TITLE_CAP_CHARS),
            "image": window.image,
            "pid": window.pid,
            "rect": serde_json::json!([window.left, window.top, window.right, window.bottom]),
            "elements": elements,
        }));
    }
    rows
}

/// The lowercased executable stem behind a window handle, empty when the OS cannot name it. This is
/// what an allowlist decision needs: a window has no identity beyond the process that paints it.
pub fn image_of(hwnd: HWND) -> String {
    let mut pid = 0u32;
    unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
    if pid == 0u32 {
        return String::new();
    }
    let process = unsafe { crate::win_ffi::OpenProcess(crate::win_ffi::PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if process.is_null() {
        return String::new();
    }
    let mut buffer = [0u16; 512];
    let mut length = buffer.len() as u32;
    let ok = unsafe { QueryFullProcessImageNameW(process, 0, buffer.as_mut_ptr(), &mut length) };
    unsafe { crate::win_ffi::CloseHandle(process) };
    if ok == 0 {
        return String::new();
    }
    let full = String::from_utf16_lossy(&buffer[..(length as usize).min(buffer.len())]);
    full.rsplit('\\').next().unwrap_or(full.as_str()).to_lowercase()
}

/// The process behind a window handle, 0 when the OS will not say.
pub fn pid_of(hwnd: HWND) -> u32 {
    let mut pid = 0u32;
    unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
    pid
}

/// The title a window carries, clipped. An untitled window is still a real window, so this answers
/// with an empty string rather than hiding it.
fn title_of(hwnd: HWND) -> String {
    let length = unsafe { GetWindowTextLengthW(hwnd) };
    if length <= 0 {
        return String::new();
    }
    let mut buffer = vec![0u16; (length as usize).min(TITLE_CAP_CHARS) + 1usize];
    let written = unsafe { GetWindowTextW(hwnd, buffer.as_mut_ptr(), (buffer.len()) as i32) };
    if written <= 0 {
        return String::new();
    }
    clip_text(String::from_utf16_lossy(&buffer[..(written as usize).min(buffer.len())]).as_str(), TITLE_CAP_CHARS)
}

/// A control's class name: `Button`, `Edit`, `StaticText` for classic Win32 UI, a container name for
/// everything else. An empty class is not a lie about a real control, it is the OS not naming one.
fn class_of(hwnd: HWND) -> String {
    let mut buffer = vec![0u16; 256];
    let written = unsafe { GetClassNameW(hwnd, buffer.as_mut_ptr(), 256) };
    if written <= 0 {
        return String::new();
    }
    String::from_utf16_lossy(&buffer[..(written as usize).min(buffer.len())])
}

/// The window's rectangle in screen coordinates; a window the OS will not report sits at zero so the
/// tree can still name it.
fn rect_of(hwnd: HWND) -> WinRect {
    let mut rect = WinRect { left: 0, top: 0, right: 0, bottom: 0 };
    if unsafe { GetWindowRect(hwnd, &mut rect as *mut WinRect) } == 0 {
        return rect;
    }
    rect
}

/// One window described: its own facts plus the child windows under it down to OBSERVE_MAX_DEPTH. The
/// walk is bounded twice - by depth and by CHILDREN_VISITED children per window - so a desktop holding
/// a thousand widgets costs a fixed number of calls.
pub fn describe(hwnd: HWND) -> WindowFact {
    let rect = rect_of(hwnd);
    let fact = WindowFact {
        hwnd: hwnd as usize,
        pid: pid_of(hwnd),
        left: rect.left,
        top: rect.top,
        right: rect.right,
        bottom: rect.bottom,
        title: title_of(hwnd),
        image: image_of(hwnd),
        elements: descendants(hwnd, OBSERVE_MAX_ELEMENTS),
    };
    fact
}

/// The child windows below one handle, flattened with their depth. Handles stay pointers for the whole
/// walk because the walk runs on the thread that started it; nothing here crosses a thread boundary.
fn descendants(root: HWND, budget: usize) -> Vec<ElementFact> {
    let mut facts: Vec<ElementFact> = Vec::new();
    if budget == 0usize {
        return facts;
    }

    struct Kid {
        sink: Vec<ElementFact>,
        more: Vec<usize>,
        room: usize,
        depth: usize,
    }

    unsafe extern "system" fn kid(hwnd: HWND, lparam: isize) -> i32 {
        let walk = &mut *(lparam as *mut Kid);
        if walk.room == 0usize {
            return 0;
        }
        if unsafe { IsWindowVisible(hwnd) } == 0 {
            return 1;
        }
        let rect = rect_of(hwnd);
        walk.sink.push(ElementFact {
            depth: walk.depth,
            left: rect.left,
            top: rect.top,
            right: rect.right,
            bottom: rect.bottom,
            label: class_of(hwnd),
            name: clip_text(title_of(hwnd).as_str(), NAME_CAP_CHARS),
            source: "msaa-window".to_string(),
        });
        walk.more.push(hwnd as usize);
        walk.room -= 1usize;
        1
    }

    let mut frontier: Vec<usize> = Vec::new();
    frontier.push(root as usize);
    let mut depth = 0usize;
    while !frontier.is_empty() && depth < OBSERVE_MAX_DEPTH && facts.len() < budget {
        let mut next: Vec<usize> = Vec::new();
        for handle in frontier {
            if facts.len() >= budget {
                break;
            }
            let mut walk = Kid {
                depth: depth + 1usize,
                room: (budget - facts.len()).min(CHILDREN_VISITED),
                sink: Vec::new(),
                more: Vec::new(),
            };
            let _ = unsafe { EnumChildWindows(handle as HWND, kid, &mut walk as *mut Kid as isize) };
            facts.extend(walk.sink);
            next.extend(walk.more);
        }
        frontier = next;
        depth += 1usize;
    }
    facts
}

/// Every visible top-level window this process can see, with its own pid excluded: this app's windows
/// are never observed, and a click must never be aimed at the UI that is drawing the reply. A title
/// filter narrows the list; an empty filter asks for all of it.
pub fn census(title_filter: Option<String>) -> Vec<WindowFact> {
    struct Top {
        own_pid: u32,
        needle: String,
        hits: Vec<usize>,
    }

    unsafe extern "system" fn visit(hwnd: HWND, lparam: isize) -> i32 {
        let seen = &mut *(lparam as *mut Top);
        if seen.hits.len() >= WINDOW_CAP {
            return 0;
        }
        if unsafe { IsWindowVisible(hwnd) } == 0 {
            return 1;
        }
        let pid = pid_of(hwnd);
        if pid == 0u32 || pid == seen.own_pid {
            return 1;
        }
        let title = title_of(hwnd);
        if !seen.needle.is_empty() && !title.to_lowercase().contains(seen.needle.as_str()) {
            return 1;
        }
        seen.hits.push(hwnd as usize);
        1
    }

    let own = unsafe { GetCurrentProcessId() };
    let mut top = Top {
        needle: title_filter.map(|text| text.to_lowercase()).unwrap_or(String::new()),
        hits: Vec::new(),
        own_pid: own,
    };
    let _ = unsafe { EnumWindows(visit, &mut top as *mut Top as isize) };
    let windows: Vec<WindowFact> = top.hits.iter().map(|handle| describe(*handle as HWND)).collect::<Vec<WindowFact>>();
    windows
}

/// Does this window answer a query within MSAA_CALL_TIMEOUT_MS? WHY the message is WM_QUERYENDSESSION:
/// it is one of the codes this tree already declares, it answers with a value and changes no window
/// state, and SendMessageTimeout is what makes a stuck app cost five seconds instead of hanging the
/// reply - the deferral switch MSAA keeps for its own windows has no equivalent here, so the timeout is
/// the honest bound. False means "did not answer in time", never "the window is closed". The symbol is
/// resolved through GetModuleHandleW plus GetProcAddress because this toolchain carries no import symbol
/// for SendMessageTimeout: a link-time declaration would break the release build, and a kernel that does
/// not export it answers false, which refuses an act rather than pretending the desktop is live.
pub fn answers(hwnd: HWND) -> bool {
    let module_name: Vec<u16> = "user32.dll".encode_utf16().chain(std::iter::once(0)).collect();
    let module = unsafe { crate::win_ffi::GetModuleHandleW(module_name.as_ptr()) };
    if module.is_null() {
        return false;
    }
    let sender: Option<SendMsg> = unsafe { crate::win_ffi::sym(module, b"SendMessageTimeout\0") };
    match sender {
        Some(call) => {
            let mut result = 0isize;
            (unsafe { call(hwnd, crate::win::WM_QUERYENDSESSION, 0usize, 0isize, 0u32, MSAA_CALL_TIMEOUT_MS, &mut result as *mut isize) }) != 0
        },
        None => false,
    }
}
